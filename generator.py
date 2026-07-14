"""
generator.py — Core text-to-image + image-to-image engine for the local SDXL generator.

This module owns the heavy lifting: loading Stable Diffusion XL pipelines (and
the optional SDXL refiner), applying the memory-saving strategy tuned for an
8 GB RTX 5060, swapping schedulers, and running generation with reproducible
per-image seeds. Images are saved as PNGs with full metadata embedded in PNG
text chunks plus a sidecar JSON.

Two modes are supported:
    - txt2img  : generate() — optional SDXL refiner ensemble.
    - img2img  : generate_img2img() — transforms an input image. The img2img
                 pipeline is built from the already-loaded base pipeline's
                 components (via from_pipe), so it costs no extra download and
                 reuses the same offload/memory setup.

cli.py and app.py both depend on the public interface defined here:
    - class ModelManager  (get_pipeline / set_scheduler / generate / generate_img2img)
    - manager  (module-level singleton)
    - OutOfVRAMError
"""

import gc
import json
import random
import uuid
from datetime import datetime
from pathlib import Path

import torch
from diffusers import (
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusionXLPipeline,
)
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import config


# ── Custom errors ────────────────────────────────────────────────────────────
class OutOfVRAMError(RuntimeError):
    """Raised when generation runs out of GPU memory, with a fix-it message."""


_OOM_MESSAGE = (
    "Out of VRAM. Lower --size or --n, or set SEQUENTIAL_OFFLOAD = True in "
    "config.py (slower but uses less VRAM)."
)

# The refiner hands off at this fraction of the denoising schedule. The base
# pipeline does the first 80% (structure/composition), the refiner the last 20%
# (fine detail). Both halves must agree on the same split.
_REFINER_DENOISING_SPLIT = 0.8


class ModelManager:
    """Lazy-loads and caches SDXL pipelines, then drives generation.

    Only one base pipeline lives in memory at a time; switching models frees the
    previous one first. The refiner and the img2img pipeline are derived on
    demand. The img2img pipeline shares the base pipeline's weights, so it adds
    no extra VRAM/RAM or downloads.
    """

    def __init__(self):
        self.pipe = None              # currently loaded base (txt2img) pipeline
        self.current_model = None     # model_key of the loaded base pipeline
        self.refiner = None           # lazily loaded SDXL refiner pipeline
        self.img2img_pipe = None      # img2img pipeline derived from the base
        self.img2img_model = None     # model_key the img2img pipe was built for
        self.current_scheduler = None  # friendly scheduler name in effect
        self.last_metadata = []       # metadata dicts from the last generate*()

    # ── Pipeline loading ─────────────────────────────────────────────────────
    def get_pipeline(self, model_key: str):
        """Return the base pipeline for ``model_key``, loading + caching as needed.

        If the requested model is already loaded, the cached pipeline is
        returned untouched. Otherwise the previously loaded base pipeline (plus
        any refiner / img2img derivative) is freed before the new one is loaded,
        so we never hold two big models on the 8 GB card at once.
        """
        # Fast path: already loaded.
        if self.pipe is not None and self.current_model == model_key:
            return self.pipe

        meta = config.MODELS.get(model_key)
        if meta is None:
            raise ValueError(
                f"Unknown model '{model_key}'. "
                f"Known models: {', '.join(config.MODELS)}"
            )

        # Free the old pipeline (and its derivatives) before loading the new one.
        if self.pipe is not None:
            del self.pipe
            del self.refiner
            del self.img2img_pipe
            self.pipe = None
            self.refiner = None
            self.img2img_pipe = None
            self.img2img_model = None
            gc.collect()
            torch.cuda.empty_cache()

        # FLUX uses a completely different pipeline class + quantization path.
        if meta.get("pipeline") == "flux":
            return self._load_flux(model_key)

        hf_id = meta["hf_id"]
        print(f"[generator] Loading base pipeline '{model_key}' ({hf_id})...")

        # Prefer the fp16 weight variant; some repos don't ship one, so retry
        # without the variant arg if it fails.
        try:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                hf_id,
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
            )
            print("[generator] Loaded with variant='fp16'.")
        except Exception as exc:  # noqa: BLE001 - we genuinely want any failure
            print(
                f"[generator] variant='fp16' unavailable ({exc}); "
                "retrying without variant."
            )
            pipe = StableDiffusionXLPipeline.from_pretrained(
                hf_id,
                torch_dtype=torch.float16,
                use_safetensors=True,
            )
            print("[generator] Loaded without variant.")

        # Apply the memory strategy, then cache.
        self._apply_memory(pipe)
        self.pipe = pipe
        self.current_model = model_key

        # Re-apply the active scheduler to the freshly loaded pipeline (default
        # on first ever load).
        self.set_scheduler(self.current_scheduler or config.DEFAULT_SCHEDULER)

        return self.pipe

    # ── FLUX loader (quantized, low-VRAM) ────────────────────────────────────
    def _load_flux(self, model_key: str):
        """Load FLUX.1-schnell quantized to fit the 8 GB card, and cache it.

        Strategy (only way FLUX fits 8 GB VRAM + 32 GB RAM on this box):
          - Transformer: GGUF Q4 loaded via diffusers ``from_single_file`` +
            ``GGUFQuantizationConfig`` — a pre-quantized ~7 GB file, so we never
            download/hold the ~24 GB bf16 transformer.
          - T5 text encoder: loaded in bf16 then quantized to fp8 with
            optimum-quanto (the full-precision T5 is ~9.5 GB and won't fit on the
            GPU during encode; fp8 ~halves it).
          - ``enable_model_cpu_offload()`` streams each component to the GPU only
            while it runs, keeping peak VRAM under 8 GB.

        Imports are local so SDXL-only runs never pay the FLUX/quanto import cost.
        Everything here is non-gated (schnell is Apache-2.0); no HF token is used.
        """
        from accelerate import init_empty_weights  # noqa: PLC0415
        from diffusers import (  # noqa: PLC0415 - intentional lazy import
            FlowMatchEulerDiscreteScheduler,
            FluxPipeline,
            FluxTransformer2DModel,
            GGUFQuantizationConfig,
        )
        from huggingface_hub import hf_hub_download  # noqa: PLC0415
        from optimum.quanto import (  # noqa: PLC0415
            freeze,
            qfloat8,
            quantization_map,
            quantize,
            requantize,
        )
        from transformers import AutoConfig, T5EncoderModel  # noqa: PLC0415

        meta = config.MODELS[model_key]
        base = meta["hf_id"]

        # 1) Pre-quantized GGUF transformer (downloaded once, then cached by HF).
        print(
            f"[generator] Loading FLUX transformer "
            f"(GGUF {meta['gguf_transformer_file']})..."
        )
        gguf_path = hf_hub_download(
            meta["gguf_transformer_repo"], meta["gguf_transformer_file"]
        )
        # `config=`/`subfolder=` point at the NON-GATED mirror's transformer
        # config.json. Without this, from_single_file falls back to the gated
        # black-forest-labs repo for the config and 401s. Only config.json is
        # fetched here; the actual weights come from the GGUF file.
        transformer = FluxTransformer2DModel.from_single_file(
            gguf_path,
            quantization_config=GGUFQuantizationConfig(
                compute_dtype=torch.bfloat16
            ),
            torch_dtype=torch.bfloat16,
            config=base,
            subfolder="transformer",
        )

        # 2) T5 encoder as fp8 (optimum-quanto). Pure-torch: no compiled quant
        #    kernels, so it's safe on the Blackwell (sm_120) card.
        #
        #    COLD-START CACHE: quantizing the 9.5 GB T5 takes minutes, and it
        #    happens on every fresh process (the CLI/skill spawn one per image).
        #    So we do it ONCE, persist the fp8 weights + quantization map, and on
        #    later runs reload them straight into an empty model via requantize()
        #    — no re-download, no re-quantize. Cuts FLUX cold-start from ~5-8 min
        #    to ~1 min.
        cache_dir = Path(__file__).resolve().parent / ".flux_t5_fp8"
        weights_file = cache_dir / "t5_fp8.pt"
        qmap_file = cache_dir / "quantization_map.json"

        if weights_file.exists() and qmap_file.exists():
            print("[generator] Loading cached fp8 T5 text encoder...")
            t5_config = AutoConfig.from_pretrained(
                base, subfolder="text_encoder_2"
            )
            # Build the empty shell in bf16 so the non-quantized params (embeddings,
            # layernorms) match the fp8 layers' bf16 compute dtype — otherwise the
            # default float32 shell triggers a Float/BFloat16 matmul mismatch.
            prev_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                with init_empty_weights():
                    text_encoder_2 = T5EncoderModel(t5_config)
            finally:
                torch.set_default_dtype(prev_dtype)
            with open(qmap_file, encoding="utf-8") as fh:
                qmap = json.load(fh)
            # torch.load (not safetensors) round-trips quanto tensor types and
            # T5's tied embed/shared weights, which safetensors refuses to save.
            state_dict = torch.load(str(weights_file), map_location="cpu")
            requantize(text_encoder_2, state_dict, qmap, device="cpu")
            text_encoder_2.eval()
        else:
            print("[generator] Loading + fp8-quantizing the T5 text encoder "
                  "(one-time; result cached for fast future loads)...")
            text_encoder_2 = T5EncoderModel.from_pretrained(
                base, subfolder="text_encoder_2", torch_dtype=torch.bfloat16
            )
            quantize(text_encoder_2, weights=qfloat8)
            freeze(text_encoder_2)
            cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(text_encoder_2.state_dict(), str(weights_file))
            with open(qmap_file, "w", encoding="utf-8") as fh:
                json.dump(quantization_map(text_encoder_2), fh)
            print(f"[generator] Cached fp8 T5 to {cache_dir}")

        # 3) Assemble the pipeline from the non-gated base repo (CLIP/VAE/
        #    tokenizers/scheduler) with our quantized transformer + T5.
        # Build the FlowMatch scheduler in code rather than from the mirror: the
        # non-gated mirror ships it as scheduler/config.json (not the
        # scheduler_config.json diffusers expects), so loading it from the repo
        # fails. schnell uses the default FlowMatchEuler config.
        print("[generator] Assembling FluxPipeline + enabling CPU offload...")
        scheduler = FlowMatchEulerDiscreteScheduler()
        pipe = FluxPipeline.from_pretrained(
            base,
            transformer=transformer,
            text_encoder_2=text_encoder_2,
            scheduler=scheduler,
            torch_dtype=torch.bfloat16,
        )
        # CPU offload keeps peak VRAM ~7.5 GB (under the 8 GB card). NOTE: FLUX is
        # inherently slow here (~100 s/step) regardless of offload-vs-resident,
        # because the Q4 GGUF transformer dequantizes to bf16 on every forward and
        # the dequantized working set exceeds 8 GB. Keeping it resident was tried
        # and was no faster while peaking at ~9.9 GB (spilling to shared RAM), so
        # offload is the better choice. Fast FLUX on 8 GB needs fused-kernel NF4
        # (bitsandbytes) or a ComfyUI backend — see README.
        pipe.enable_model_cpu_offload()
        if config.VAE_TILING:
            pipe.vae.enable_tiling()
        if config.VAE_SLICING:
            pipe.vae.enable_slicing()

        # FLUX has its own FlowMatch scheduler; SDXL samplers don't apply, so we
        # leave current_scheduler untouched and report a native label later.
        self.pipe = pipe
        self.current_model = model_key
        print("[generator] FLUX ready.")
        return self.pipe

    # ── Memory strategy ──────────────────────────────────────────────────────
    def _apply_memory(self, pipe):
        """Apply the configured memory-saving strategy to ``pipe`` in order.

        CRITICAL: when offload is enabled we must NOT also call ``.to("cuda")`` —
        the offload hooks manage device placement themselves and an explicit
        ``.to()`` breaks them.
        """
        if config.CPU_OFFLOAD:
            pipe.enable_model_cpu_offload()
        elif config.SEQUENTIAL_OFFLOAD:
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to("cuda")

        # VAE / attention memory savers (safe to combine with offload).
        if config.ATTENTION_SLICING:
            pipe.enable_attention_slicing()
        # NOTE: the pipeline-level enable_vae_tiling/slicing helpers are
        # deprecated in diffusers 0.38 (removed in 0.40) in favour of calling
        # the methods on the VAE directly, so we go straight to pipe.vae.
        if config.VAE_TILING:
            pipe.vae.enable_tiling()
        if config.VAE_SLICING:
            pipe.vae.enable_slicing()
        # Default SDPA attention is used; we deliberately do not touch xformers.

    # ── Scheduler swapping ───────────────────────────────────────────────────
    def _apply_scheduler(self, pipe, name: str):
        """Set ``pipe``'s scheduler to the one named ``name`` (shared helper)."""
        entry = config.SCHEDULERS.get(name)
        if entry is None:
            raise ValueError(
                f"Unknown scheduler '{name}'. "
                f"Known schedulers: {', '.join(config.SCHEDULERS)}"
            )
        cls, extra = entry
        pipe.scheduler = cls.from_config(pipe.scheduler.config, **extra)

    def set_scheduler(self, name: str):
        """Swap the active base pipeline's scheduler to the one named ``name``."""
        # Validate even when no pipe is loaded yet.
        if name not in config.SCHEDULERS:
            raise ValueError(
                f"Unknown scheduler '{name}'. "
                f"Known schedulers: {', '.join(config.SCHEDULERS)}"
            )

        # No pipeline loaded yet — just remember the choice; it gets applied
        # right after the next pipeline load.
        if self.pipe is None:
            self.current_scheduler = name
            return

        self._apply_scheduler(self.pipe, name)
        self.current_scheduler = name

    # ── Refiner (lazy) ───────────────────────────────────────────────────────
    def _get_refiner(self):
        """Load (once) and return the independent SDXL refiner pipeline.

        Loaded as a fully independent pipeline rather than sharing
        text_encoder_2 / vae with the base pipe: sharing components across two
        cpu-offloaded pipelines causes device-mismatch bugs, and with 32 GB of
        system RAM an independent load is the safe choice.
        """
        if self.refiner is not None:
            return self.refiner

        print(f"[generator] Loading refiner ({config.REFINER_HF_ID})...")
        try:
            refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                config.REFINER_HF_ID,
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
            )
            print("[generator] Refiner loaded with variant='fp16'.")
        except Exception as exc:  # noqa: BLE001 - any failure -> retry path
            print(
                f"[generator] Refiner variant='fp16' unavailable ({exc}); "
                "retrying without variant."
            )
            refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                config.REFINER_HF_ID,
                torch_dtype=torch.float16,
                use_safetensors=True,
            )
            print("[generator] Refiner loaded without variant.")

        self._apply_memory(refiner)
        self.refiner = refiner
        return self.refiner

    # ── img2img pipeline (independent load) ──────────────────────────────────
    def _get_img2img_pipe(self, model_key: str):
        """Load (once per model) and return an SDXL img2img pipeline.

        Loaded independently via ``from_pretrained`` (same cached weights, no new
        download) and given its OWN ``enable_model_cpu_offload`` setup via
        ``_apply_memory``. We deliberately do NOT build it from the base pipe
        with ``from_pipe``: when the base has model-cpu-offload active, from_pipe
        does not carry the offload hooks across, leaving the shared modules on
        the CPU — which makes generation run hundreds of times slower. An
        independent load costs ~7 GB of system RAM (fine on 32 GB) and keeps
        inference on the GPU.
        """
        if self.img2img_pipe is not None and self.img2img_model == model_key:
            return self.img2img_pipe

        meta = config.MODELS.get(model_key)
        if meta is None:
            raise ValueError(
                f"Unknown model '{model_key}'. "
                f"Known models: {', '.join(config.MODELS)}"
            )

        # Free a stale img2img pipe built for a different model.
        if self.img2img_pipe is not None:
            del self.img2img_pipe
            self.img2img_pipe = None
            gc.collect()
            torch.cuda.empty_cache()

        hf_id = meta["hf_id"]
        print(f"[generator] Loading img2img pipeline '{model_key}' ({hf_id})...")
        try:
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                hf_id,
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
            )
            print("[generator] img2img loaded with variant='fp16'.")
        except Exception as exc:  # noqa: BLE001 - any failure -> retry path
            print(
                f"[generator] img2img variant='fp16' unavailable ({exc}); "
                "retrying without variant."
            )
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                hf_id,
                torch_dtype=torch.float16,
                use_safetensors=True,
            )
            print("[generator] img2img loaded without variant.")

        self._apply_memory(pipe)
        self.img2img_pipe = pipe
        self.img2img_model = model_key
        return self.img2img_pipe

    # ── Dimension safety ─────────────────────────────────────────────────────
    def _snap_dim(self, value: int) -> int:
        """Round ``value`` to the nearest valid multiple and clamp to bounds.

        Prints a warning if the snapped value differs from what was requested so
        the caller knows their exact size wasn't honored.
        """
        multiple = config.DIM_MULTIPLE
        snapped = int(round(value / multiple) * multiple)
        snapped = max(config.MIN_DIM, min(config.MAX_DIM, snapped))

        if snapped != value:
            print(
                f"[generator] Adjusted dimension {value} -> {snapped} "
                f"(must be a multiple of {multiple} within "
                f"[{config.MIN_DIM}, {config.MAX_DIM}])."
            )
        return snapped

    def _prepare_image(self, image) -> Image.Image:
        """Load + resize/crop an input image to SDXL-friendly dimensions.

        Behaviour (documented): the image is converted to RGB, scaled so its
        long side is at most MAX_DIM and its short side at least MIN_DIM (aspect
        ratio preserved), then centre-cropped so both sides are exact multiples
        of DIM_MULTIPLE. Cropping removes at most ``DIM_MULTIPLE - 1`` pixels per
        side. The resulting size becomes the output size.
        """
        img = Image.open(image) if isinstance(image, (str, Path)) else image
        img = img.convert("RGB")

        w, h = img.size
        # Scale the long side down to <= MAX_DIM.
        scale_down = min(1.0, config.MAX_DIM / max(w, h))
        w, h = max(1, int(w * scale_down)), max(1, int(h * scale_down))
        # Scale the short side up to >= MIN_DIM.
        scale_up = max(1.0, config.MIN_DIM / min(w, h))
        w, h = int(w * scale_up), int(h * scale_up)
        if (w, h) != img.size:
            img = img.resize((w, h), Image.LANCZOS)

        # Centre-crop down to multiples of DIM_MULTIPLE.
        mult = config.DIM_MULTIPLE
        cw, ch = (w // mult) * mult, (h // mult) * mult
        cw = max(config.MIN_DIM, cw)
        ch = max(config.MIN_DIM, ch)
        if (cw, ch) != (w, h):
            left = max(0, (w - cw) // 2)
            top = max(0, (h - ch) // 2)
            img = img.crop((left, top, left + cw, top + ch))
        return img

    # ── Saving (shared by txt2img and img2img) ───────────────────────────────
    def _save(self, image, metadata: dict) -> str:
        """Persist ``image`` + ``metadata`` to disk and return the PNG path.

        Metadata is embedded in PNG text chunks AND written as a sidecar JSON
        file alongside the PNG.
        """
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # Filename-safe timestamp like 20260607-184501.
        ts_raw = metadata["timestamp"]
        safe_ts = (
            ts_raw.replace(":", "")
            .replace("-", "")
            .replace("T", "-")
            .replace(" ", "-")
        )
        short_uid = uuid.uuid4().hex[:6]  # 6-char collision guard
        filename = f"{safe_ts}_{metadata['model']}_{metadata['seed']}_{short_uid}.png"
        png_path = config.OUTPUT_DIR / filename

        # Embed every metadata field into PNG text chunks.
        pnginfo = PngInfo()
        for key, value in metadata.items():
            pnginfo.add_text(key, str(value))
        image.save(png_path, pnginfo=pnginfo)

        # Sidecar JSON next to the PNG.
        json_path = png_path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

        return str(png_path)

    def _raise_if_oom(self, exc):
        """Translate a CUDA out-of-memory error into a friendly OutOfVRAMError."""
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or (
            isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
        )
        if is_oom:
            torch.cuda.empty_cache()
            raise OutOfVRAMError(_OOM_MESSAGE) from exc
        raise exc

    # ── txt2img generation ───────────────────────────────────────────────────
    def generate(
        self,
        prompt,
        negative_prompt=None,
        model="sdxl",
        scheduler="dpmpp_2m_k",
        steps=None,
        guidance=None,
        seed=-1,
        width=None,
        height=None,
        num_images=1,
        use_refiner=False,
    ) -> list:
        """Generate ``num_images`` images for ``prompt`` and save each to disk.

        Returns a list of ``(PIL.Image, png_path_str)`` tuples. Images are
        generated one at a time with per-image seeds so each is individually
        reproducible and VRAM stays low on the 8 GB card.
        """
        meta = config.MODELS.get(model)
        if meta is None:
            raise ValueError(
                f"Unknown model '{model}'. "
                f"Known models: {', '.join(config.MODELS)}"
            )

        # Fill unset params from model defaults.
        if steps is None:
            steps = meta["steps"]
        if guidance is None:
            guidance = meta["guidance"]
        if width is None:
            width = meta["width"]
        if height is None:
            height = meta["height"]
        is_flux = meta.get("pipeline") == "flux"

        # FLUX is distilled + guidance-free and largely IGNORES negative prompts;
        # strip them (with a note) instead of passing an arg it won't honor.
        if is_flux:
            if negative_prompt:
                print(
                    "[generator] Note: FLUX ignores negative prompts; "
                    "dropping the supplied negative prompt."
                )
            neg = None
        else:
            neg = (
                negative_prompt
                if negative_prompt is not None
                else config.DEFAULT_NEGATIVE
            )

        # Load/select pipeline. FLUX keeps its own FlowMatch scheduler, so the
        # SDXL sampler swap only applies to the SDXL family.
        self.get_pipeline(model)
        if not is_flux:
            self.set_scheduler(scheduler)

        # Snap dimensions to valid values.
        width = self._snap_dim(width)
        height = self._snap_dim(height)

        # Refiner is only honored for SDXL base with refiner support.
        refiner_active = bool(use_refiner)
        if refiner_active and not (model == "sdxl" and meta.get("supports_refiner")):
            print(
                f"[generator] Refiner requested but ignored: model '{model}' "
                "does not support it."
            )
            refiner_active = False

        # Resolve the base seed; -1 means "pick a random one".
        base_seed = random.randint(0, 2**32 - 1) if seed == -1 else seed

        # Reset the metadata log for this call.
        self.last_metadata = []
        results = []

        for i in range(num_images):
            per_image_seed = base_seed + i
            generator = torch.Generator(device="cuda").manual_seed(per_image_seed)

            try:
                if is_flux:
                    # schnell: no negative prompt, guidance ~0, native scheduler.
                    image = self.pipe(
                        prompt=prompt,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                        generator=generator,
                        max_sequence_length=meta.get("max_sequence_length", 256),
                    ).images[0]
                elif refiner_active:
                    # Base pass produces latents up to the handoff point...
                    latents = self.pipe(
                        prompt=prompt,
                        negative_prompt=neg,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                        generator=generator,
                        denoising_end=_REFINER_DENOISING_SPLIT,
                        output_type="latent",
                    ).images
                    # ...then the refiner finishes the last 20% of denoising.
                    image = self._get_refiner()(
                        prompt=prompt,
                        negative_prompt=neg,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        image=latents,
                        generator=generator,
                        denoising_start=_REFINER_DENOISING_SPLIT,
                    ).images[0]
                else:
                    image = self.pipe(
                        prompt=prompt,
                        negative_prompt=neg,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                        generator=generator,
                        num_images_per_prompt=1,
                    ).images[0]
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                self._raise_if_oom(exc)

            metadata = {
                "prompt": prompt,
                "negative_prompt": neg or "",
                "model": model,
                "scheduler": "flow_match_euler (flux native)" if is_flux else scheduler,
                "steps": steps,
                "guidance": guidance,
                "seed": per_image_seed,
                "width": width,
                "height": height,
                "refiner": refiner_active,
                "mode": "txt2img",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }

            png_path = self._save(image, metadata)
            self.last_metadata.append(metadata)
            results.append((image, png_path))

        return results

    # ── img2img generation ───────────────────────────────────────────────────
    def generate_img2img(
        self,
        image,
        prompt,
        negative_prompt=None,
        model="sdxl",
        scheduler="dpmpp_2m_k",
        steps=None,
        guidance=None,
        strength=0.6,
        seed=-1,
        num_images=1,
    ) -> list:
        """Transform an input image toward ``prompt`` and save each result.

        ``image`` may be a path or a PIL.Image. ``strength`` in [0, 1] controls
        how much the input is changed (0 = barely, 1 = almost ignore the input).
        Returns a list of ``(PIL.Image, png_path_str)`` tuples. The output size
        is the prepared input size (see ``_prepare_image``).
        """
        meta = config.MODELS.get(model)
        if meta is None:
            raise ValueError(
                f"Unknown model '{model}'. "
                f"Known models: {', '.join(config.MODELS)}"
            )

        if steps is None:
            steps = meta["steps"]
        if guidance is None:
            guidance = meta["guidance"]
        neg = negative_prompt if negative_prompt is not None else config.DEFAULT_NEGATIVE
        strength = max(0.0, min(1.0, float(strength)))

        # Build / fetch the img2img pipeline and set its scheduler.
        pipe = self._get_img2img_pipe(model)
        self._apply_scheduler(pipe, scheduler)
        self.current_scheduler = scheduler

        # Remember a human-readable source label for the metadata.
        source_name = Path(image).name if isinstance(image, (str, Path)) else "PIL_input"
        prepared = self._prepare_image(image)
        out_w, out_h = prepared.size

        base_seed = random.randint(0, 2**32 - 1) if seed == -1 else seed

        self.last_metadata = []
        results = []

        for i in range(num_images):
            per_image_seed = base_seed + i
            generator = torch.Generator(device="cuda").manual_seed(per_image_seed)

            try:
                out_image = pipe(
                    prompt=prompt,
                    negative_prompt=neg,
                    image=prepared,
                    strength=strength,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=generator,
                ).images[0]
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                self._raise_if_oom(exc)

            metadata = {
                "prompt": prompt,
                "negative_prompt": neg,
                "model": model,
                "scheduler": scheduler,
                "steps": steps,
                "guidance": guidance,
                "strength": strength,
                "seed": per_image_seed,
                "width": out_w,
                "height": out_h,
                "source": source_name,
                "refiner": False,
                "mode": "img2img",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }

            png_path = self._save(out_image, metadata)
            self.last_metadata.append(metadata)
            results.append((out_image, png_path))

        return results


# ── Module-level singleton (imported by cli.py and app.py) ───────────────────
manager = ModelManager()

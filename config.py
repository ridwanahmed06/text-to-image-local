"""
config.py — Central configuration for the local text-to-image generator.

Everything tunable lives here: where images go, which models exist and their
sensible defaults, the memory strategy for the 8 GB RTX 5060, the default
negative prompt, and the selectable schedulers (samplers).

generator.py, cli.py, and app.py all import from this module so there is a
single source of truth.
"""

from pathlib import Path

from diffusers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
)

# ── Where generated PNGs + sidecar JSON metadata are written ────────────────
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


# ── Model registry ──────────────────────────────────────────────────────────
# Each model: the Hugging Face id, the diffusers pipeline FAMILY, and sensible
# defaults (steps / guidance / size). `pipeline` selects the loader in
# generator.py: "sdxl" -> StableDiffusionXLPipeline (sdxl/anime/turbo all share
# it), "flux" -> the quantized FluxPipeline path. `supports_refiner` gates the
# optional SDXL refiner ensemble (only the SDXL base is compatible with it).
MODELS = {
    "sdxl": {
        "hf_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "pipeline": "sdxl",
        "steps": 32,
        "guidance": 7.0,
        "width": 1024,
        "height": 1024,
        "supports_refiner": True,
    },
    # FLUX.1-schnell (Apache-2.0, 4-step). Best prompt adherence + in-image text.
    # Quantized to fit 8 GB: GGUF Q4 transformer (diffusers-native, pre-quantized
    # ~7 GB) + fp8 T5 text encoder (optimum-quanto) + model CPU offload. schnell
    # is a distilled, guidance-free model: guidance MUST stay ~0 and it largely
    # IGNORES negative prompts, so generator.py strips them. NOT the default
    # (slow on 8 GB, ~60 s/img) and NOT gated.
    "flux": {
        # NON-GATED diffusers mirror of FLUX.1-schnell (the official BFL repo is
        # gated and needs a token; this mirror provides CLIP/VAE/tokenizers/
        # scheduler/T5 in diffusers layout with no auth). schnell is Apache-2.0.
        "hf_id": "Niansuh/FLUX.1-schnell",
        "pipeline": "flux",
        "dtype": "bfloat16",
        "gguf_transformer_repo": "city96/FLUX.1-schnell-gguf",
        "gguf_transformer_file": "flux1-schnell-Q4_K_S.gguf",
        "t5_quant": "fp8",            # optimum-quanto qfloat8 on text_encoder_2
        "max_sequence_length": 256,
        "steps": 4,
        "guidance": 0.0,
        "width": 1024,
        "height": 1024,
        "supports_refiner": False,
        "ignores_negative": True,
    },
    # SDXL-based anime / illustration finetune. Drop-in SDXL checkpoint (same
    # loader, same VRAM), non-gated. Uses danbooru-style tag prompting; quality
    # tags (masterpiece, best quality, ...) belong in the positive prompt.
    "anime": {
        "hf_id": "cagliostrolab/animagine-xl-4.0",
        "pipeline": "sdxl",
        "steps": 30,
        "guidance": 6.5,
        "width": 1024,
        "height": 1024,
        "supports_refiner": False,
    },
    "turbo": {
        "hf_id": "stabilityai/sdxl-turbo",
        "pipeline": "sdxl",
        "steps": 4,
        "guidance": 0.0,
        "width": 512,
        "height": 512,
        "supports_refiner": False,
    },
}

# Optional second-stage refiner for SDXL base (lazy-loaded only when requested).
REFINER_HF_ID = "stabilityai/stable-diffusion-xl-refiner-1.0"

DEFAULT_MODEL = "sdxl"


# ── Memory strategy (tuned for 8 GB VRAM + 32 GB system RAM) ─────────────────
# CPU_OFFLOAD moves model weights to RAM and streams them to the GPU on demand:
# this is what lets the 8 GB card run SDXL (+ refiner). Keep it ON by default.
# SEQUENTIAL_OFFLOAD is the extreme low-VRAM fallback (much slower) — flip it on
# only if you still hit out-of-memory with CPU_OFFLOAD.
USE_FP16 = True
CPU_OFFLOAD = True
SEQUENTIAL_OFFLOAD = False
ATTENTION_SLICING = True
VAE_TILING = True
VAE_SLICING = True


# ── Default negative prompt (general-purpose quality guard) ──────────────────
DEFAULT_NEGATIVE = (
    "blurry, low quality, low resolution, jpeg artifacts, watermark, signature, "
    "text, logo, deformed, disfigured, bad anatomy, extra limbs, extra fingers, "
    "mutated hands, poorly drawn face, out of frame, cropped, worst quality, "
    "lowres, grainy, oversaturated, ugly, duplicate"
)


# ── Schedulers (samplers) ────────────────────────────────────────────────────
# Friendly name -> (SchedulerClass, extra_from_config_kwargs).
# Swapped at runtime via SchedulerClass.from_config(pipe.scheduler.config, **extra).
SCHEDULERS = {
    "euler": (EulerDiscreteScheduler, {}),
    "euler_a": (EulerAncestralDiscreteScheduler, {}),
    "dpmpp_2m": (DPMSolverMultistepScheduler, {}),
    "dpmpp_2m_k": (DPMSolverMultistepScheduler, {"use_karras_sigmas": True}),
    "ddim": (DDIMScheduler, {}),
}

DEFAULT_SCHEDULER = "dpmpp_2m_k"


# ── Dimension safety bounds for SDXL ─────────────────────────────────────────
# Requested width/height are snapped to a multiple of this and clamped to
# [MIN_DIM, MAX_DIM] to avoid VAE/UNet shape errors and runaway VRAM use.
DIM_MULTIPLE = 8
MIN_DIM = 512
MAX_DIM = 1536

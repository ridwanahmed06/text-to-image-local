"""
app.py — Gradio Blocks web UI for local text-to-image generation.

Tabs:
  1. Text to Image  — generate from a prompt using diffusers pipelines
  2. Image to Image — generate using an uploaded image as a starting point
  3. Gallery        — browse saved outputs with embedded metadata

Run via: python app.py
Serves on localhost only (no share, no 0.0.0.0).
"""

import json
from pathlib import Path

import gradio as gr
from PIL import Image

import config
import generator  # imports the module-level singleton: generator.manager

# ---------------------------------------------------------------------------
# Module-level state holders (shared across handler calls in the same process)
# ---------------------------------------------------------------------------
_last_txt2img_images: list = []   # list of (PIL.Image, path_str)
_last_txt2img_seed: int = -1
_selected_gallery_path: str | None = None  # path of the image picked in the Gallery tab
_gallery_paths: list = []  # exact ordered paths currently shown in the Gallery (for index mapping)


# ---------------------------------------------------------------------------
# Helper — list output PNGs newest-first
# ---------------------------------------------------------------------------
def _list_outputs() -> list[str]:
    """Return all PNGs in OUTPUT_DIR sorted by modification time, newest first."""
    if not config.OUTPUT_DIR.exists():
        return []
    pngs = list(config.OUTPUT_DIR.glob("*.png"))
    pngs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p) for p in pngs]


# ---------------------------------------------------------------------------
# Helper — read PNG embedded metadata
# ---------------------------------------------------------------------------
def _read_png_metadata(path: str) -> str:
    """Open a PNG and return its embedded text-chunk metadata as formatted JSON."""
    try:
        img = Image.open(path)
        info = img.info  # dict of text chunks written by generator.py
        if not info:
            return "No embedded metadata found in this image."
        return json.dumps(info, indent=2, default=str)
    except Exception as exc:
        return f"Could not read metadata: {exc}"


# ---------------------------------------------------------------------------
# Build the Gradio app
# ---------------------------------------------------------------------------
with gr.Blocks(title="Text-to-Image Local") as demo:

    gr.Markdown("# Text-to-Image — Local Generator")

    # -----------------------------------------------------------------------
    # TAB 1 — Text to Image
    # -----------------------------------------------------------------------
    with gr.Tab("Text to Image"):

        with gr.Row():
            with gr.Column(scale=1):
                t2i_prompt = gr.Textbox(
                    label="Prompt",
                    lines=3,
                    placeholder="Describe what you want to generate…",
                )
                t2i_negative = gr.Textbox(
                    label="Negative Prompt",
                    lines=2,
                    value=config.DEFAULT_NEGATIVE,
                )
                t2i_model = gr.Dropdown(
                    label="Model",
                    choices=list(config.MODELS.keys()),
                    value=config.DEFAULT_MODEL,
                )
                t2i_scheduler = gr.Dropdown(
                    label="Scheduler",
                    choices=list(config.SCHEDULERS.keys()),
                    value=config.DEFAULT_SCHEDULER,
                )
                t2i_steps = gr.Slider(
                    label="Steps",
                    minimum=1, maximum=50, step=1,
                    value=config.MODELS[config.DEFAULT_MODEL]["steps"],
                )
                t2i_guidance = gr.Slider(
                    label="Guidance Scale",
                    minimum=0.0, maximum=15.0, step=0.5,
                    value=config.MODELS[config.DEFAULT_MODEL]["guidance"],
                    visible=True,
                )
                t2i_width = gr.Slider(
                    label="Width",
                    minimum=512, maximum=1536, step=64,
                    value=config.MODELS[config.DEFAULT_MODEL]["width"],
                )
                t2i_height = gr.Slider(
                    label="Height",
                    minimum=512, maximum=1536, step=64,
                    value=config.MODELS[config.DEFAULT_MODEL]["height"],
                )
                t2i_num_images = gr.Slider(
                    label="Number of Images",
                    minimum=1, maximum=4, step=1, value=1,
                )
                t2i_seed = gr.Number(
                    label="Seed (-1 = random)",
                    value=-1, precision=0,
                )
                t2i_reuse_seed = gr.Button("Reuse Last Seed")
                t2i_refiner = gr.Checkbox(
                    label="Use Refiner (SDXL only)",
                    value=False,
                    visible=True,
                )
                t2i_generate = gr.Button("Generate", variant="primary")

            with gr.Column(scale=1):
                t2i_gallery = gr.Gallery(
                    label="Generated Images",
                    columns=2,
                    height="auto",
                )
                t2i_status = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=4,
                )

        # --- model change: update sliders/visibility for turbo vs sdxl ---
        def _t2i_model_changed(model_key: str):
            cfg = config.MODELS[model_key]
            is_turbo = model_key == "turbo"
            return (
                gr.update(value=cfg["steps"]),                       # steps
                gr.update(value=cfg["guidance"], visible=not is_turbo),  # guidance
                gr.update(visible=not is_turbo),                     # refiner checkbox
            )

        t2i_model.change(
            fn=_t2i_model_changed,
            inputs=[t2i_model],
            outputs=[t2i_steps, t2i_guidance, t2i_refiner],
        )

        # --- generate handler ---
        def _t2i_generate(
            prompt, negative_prompt, model, scheduler,
            steps, guidance, width, height, num_images, seed, use_refiner,
        ):
            global _last_txt2img_images, _last_txt2img_seed
            try:
                results = generator.manager.generate(
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    model=model,
                    scheduler=scheduler,
                    steps=int(steps),
                    guidance=float(guidance),
                    seed=int(seed),
                    width=int(width),
                    height=int(height),
                    num_images=int(num_images),
                    use_refiner=use_refiner,
                )
            except generator.OutOfVRAMError:
                return [], "Out of VRAM — try fewer images, smaller size, or restart."
            except Exception as exc:
                return [], f"Generation failed: {exc}"

            _last_txt2img_images = results
            metadata = generator.manager.last_metadata
            _last_txt2img_seed = metadata[0]["seed"] if metadata else -1

            images = [img for img, _ in results]
            paths = [p for _, p in results]
            lines = [
                f"Image {i + 1}: seed={m.get('seed', '?')}  →  {paths[i]}"
                for i, m in enumerate(metadata)
            ]
            status = "Done!\n" + "\n".join(lines)
            return images, status

        t2i_generate.click(
            fn=_t2i_generate,
            inputs=[
                t2i_prompt, t2i_negative, t2i_model, t2i_scheduler,
                t2i_steps, t2i_guidance, t2i_width, t2i_height,
                t2i_num_images, t2i_seed, t2i_refiner,
            ],
            outputs=[t2i_gallery, t2i_status],
        )

        # --- reuse last seed ---
        def _reuse_seed():
            return gr.update(value=_last_txt2img_seed)

        t2i_reuse_seed.click(fn=_reuse_seed, inputs=[], outputs=[t2i_seed])

    # -----------------------------------------------------------------------
    # TAB 2 — Image to Image
    # -----------------------------------------------------------------------
    with gr.Tab("Image to Image"):

        with gr.Row():
            with gr.Column(scale=1):
                i2i_image = gr.Image(
                    label="Source Image",
                    type="pil",
                )
                i2i_send_from_t2i = gr.Button("Send Last txt2img Result Here")
                i2i_prompt = gr.Textbox(
                    label="Prompt",
                    lines=3,
                    placeholder="Describe the desired transformation…",
                )
                i2i_negative = gr.Textbox(
                    label="Negative Prompt",
                    lines=2,
                    value=config.DEFAULT_NEGATIVE,
                )
                i2i_model = gr.Dropdown(
                    label="Model",
                    choices=list(config.MODELS.keys()),
                    value=config.DEFAULT_MODEL,
                )
                i2i_scheduler = gr.Dropdown(
                    label="Scheduler",
                    choices=list(config.SCHEDULERS.keys()),
                    value=config.DEFAULT_SCHEDULER,
                )
                i2i_strength = gr.Slider(
                    label="Strength",
                    minimum=0.0, maximum=1.0, step=0.05, value=0.6,
                )
                i2i_steps = gr.Slider(
                    label="Steps",
                    minimum=1, maximum=50, step=1,
                    value=config.MODELS[config.DEFAULT_MODEL]["steps"],
                )
                i2i_guidance = gr.Slider(
                    label="Guidance Scale",
                    minimum=0.0, maximum=15.0, step=0.5,
                    value=config.MODELS[config.DEFAULT_MODEL]["guidance"],
                )
                i2i_num_images = gr.Slider(
                    label="Number of Images",
                    minimum=1, maximum=4, step=1, value=1,
                )
                i2i_seed = gr.Number(
                    label="Seed (-1 = random)",
                    value=-1, precision=0,
                )
                i2i_generate = gr.Button("Generate", variant="primary")

            with gr.Column(scale=1):
                i2i_gallery = gr.Gallery(
                    label="Generated Images",
                    columns=2,
                    height="auto",
                )
                i2i_status = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=4,
                )

        # --- send last txt2img result to img2img input ---
        def _send_to_i2i():
            if _last_txt2img_images:
                pil_img, _ = _last_txt2img_images[0]
                return gr.update(value=pil_img)
            return gr.update()

        i2i_send_from_t2i.click(fn=_send_to_i2i, inputs=[], outputs=[i2i_image])

        # --- generate handler ---
        def _i2i_generate(
            image, prompt, negative_prompt, model, scheduler,
            strength, steps, guidance, num_images, seed,
        ):
            if image is None:
                return [], "Please upload a source image before generating."
            try:
                results = generator.manager.generate_img2img(
                    image=image,
                    prompt=prompt,
                    negative_prompt=negative_prompt or None,
                    model=model,
                    scheduler=scheduler,
                    steps=int(steps),
                    guidance=float(guidance),
                    strength=float(strength),
                    seed=int(seed),
                    num_images=int(num_images),
                )
            except generator.OutOfVRAMError:
                return [], "Out of VRAM — try fewer images, lower strength, or restart."
            except Exception as exc:
                return [], f"Generation failed: {exc}"

            metadata = generator.manager.last_metadata
            images = [img for img, _ in results]
            paths = [p for _, p in results]
            lines = [
                f"Image {i + 1}: seed={m.get('seed', '?')}  →  {paths[i]}"
                for i, m in enumerate(metadata)
            ]
            status = "Done!\n" + "\n".join(lines)
            return images, status

        i2i_generate.click(
            fn=_i2i_generate,
            inputs=[
                i2i_image, i2i_prompt, i2i_negative, i2i_model, i2i_scheduler,
                i2i_strength, i2i_steps, i2i_guidance, i2i_num_images, i2i_seed,
            ],
            outputs=[i2i_gallery, i2i_status],
        )

    # -----------------------------------------------------------------------
    # TAB 3 — Gallery
    # -----------------------------------------------------------------------
    with gr.Tab("Gallery"):

        with gr.Row():
            gallery_refresh = gr.Button("Refresh")
            gallery_delete = gr.Button("Delete Selected Image", variant="stop")
        _gallery_paths = _list_outputs()  # initial displayed order (module-level)
        gallery_view = gr.Gallery(
            label="Saved Outputs (newest first)",
            columns=4,
            height="auto",
            value=_gallery_paths,
        )
        gallery_meta = gr.Textbox(
            label="Image Metadata (select an image to view; click Delete to remove it)",
            interactive=False,
            lines=12,
        )

        # --- refresh: reload the list, remember the new order, clear selection ---
        def _refresh_gallery():
            global _selected_gallery_path, _gallery_paths
            _selected_gallery_path = None
            _gallery_paths = _list_outputs()
            return gr.update(value=_gallery_paths), ""

        gallery_refresh.click(
            fn=_refresh_gallery, inputs=[], outputs=[gallery_view, gallery_meta]
        )

        # --- on select: map the click index against the EXACT shown order ---
        def _on_gallery_select(evt: gr.SelectData):
            global _selected_gallery_path
            idx = evt.index
            # idx maps into _gallery_paths, the same list handed to the Gallery,
            # so the file we remember is always the one actually clicked.
            if idx is None or idx < 0 or idx >= len(_gallery_paths):
                _selected_gallery_path = None
                return "Could not resolve the selected image. Click Refresh and try again."
            _selected_gallery_path = _gallery_paths[idx]
            return _read_png_metadata(_selected_gallery_path)

        gallery_view.select(fn=_on_gallery_select, inputs=[], outputs=[gallery_meta])

        # --- delete: remove the selected PNG + its .json sidecar, then refresh ---
        def _delete_selected():
            global _selected_gallery_path, _gallery_paths
            target = _selected_gallery_path
            if not target:
                return gr.update(value=_gallery_paths), "Select an image first, then click Delete."
            png = Path(target)
            name = png.name
            try:
                if png.exists():
                    png.unlink()
                sidecar = png.with_suffix(".json")
                if sidecar.exists():
                    sidecar.unlink()
            except Exception as exc:  # surface a friendly message, no crash
                _gallery_paths = _list_outputs()
                return gr.update(value=_gallery_paths), f"Could not delete {name}: {exc}"
            _selected_gallery_path = None
            _gallery_paths = _list_outputs()  # re-read so the deleted file is really gone
            return gr.update(value=_gallery_paths), f"Deleted {name} (and its .json sidecar)."

        gallery_delete.click(
            fn=_delete_selected, inputs=[], outputs=[gallery_view, gallery_meta]
        )


# ---------------------------------------------------------------------------
# Entry point — localhost only
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo.queue()  # queue prevents timeout on long generations
    # localhost only (no share link, no 0.0.0.0); inbrowser auto-opens the tab.
    demo.launch(share=False, inbrowser=True)

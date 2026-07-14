# text-to-image-local

A 100% local, free text-to-image + image-to-image generator built on HuggingFace `diffusers`. No paid APIs, no HF token, nothing leaves the machine. It is **tuned for exactly one box** — RTX 5060 (8 GB VRAM, Blackwell/sm_120), 32 GB RAM, Windows 11, Python 3.12 — and most of the odd-looking code here exists to make an 8 GB card run models that want far more. It works today; it's a git repo with real history.

The global **`image-gen` skill drives this project**: it shells out to `venv\Scripts\python.exe cli.py`, stages results in `.tmp/image-gen/`, and only moves them to `outputs/` when Ridwan says "save".

Workspace rules (one folder per experiment, local envs, secrets in `.env`) are in `../CLAUDE.md`.

## Always Do First

- **The venv is `venv\`, NOT `.venv\`.** The README's Requirements section says `.venv/` and it is **wrong** — every other line in it, and `run-ui.bat`, use `venv\`. Don't create a second env.
- **Never add `torch` or `torchvision` to `requirements.txt`.** They're excluded on purpose (see Environment). "Fixing" that omission breaks every generation on this card.
- **Read `config.py` first.** It's the single source of truth — `generator.py`, `cli.py`, and `app.py` all import from it. Change a default there, not in three places.
- **Assume a generation is slow and expensive before you run one.** SDXL is ~33 s; FLUX is **~7 minutes**. Don't fire off a batch to "test something."

## Organization

### Where things go

| If you're creating… | It goes in… |
|---|---|
| A model default, memory flag, scheduler, or path | `config.py` — the single source of truth |
| Pipeline loading / generation logic | `generator.py` (`ModelManager`, singleton `manager`) |
| A new CLI flag or subcommand | `cli.py` |
| A Gradio UI tab or control | `app.py` |
| A generated image you're keeping | `outputs/` — PNG + its `.json` sidecar, together |
| A throwaway/preview image, a benchmark log, a debug dump | `.tmp/` — disposable, gitignored (the `image-gen` skill uses `.tmp/image-gen/`) |
| A secret | `.env` only. Nowhere else, ever. (This project needs none — everything is local and non-gated.) |
| Something that fits nowhere above | **Ask first.** This is a 5-file project; it should stay that way. |

**Durable** (the real work — never delete without asking): `config.py`, `generator.py`, `cli.py`, `app.py`, `run-ui.bat`, `requirements.txt`, `README.md`, and everything in `outputs/`.
**Disposable** (regenerable, gitignored — safe to wipe): `.tmp/`, `__pycache__/`, `venv/`, and `.flux_t5_fp8/` (4.6 GB fp8 T5 cache — deleting it just means the next FLUX run rebuilds it, slowly).

`outputs/` is gitignored, but **it is not scratch.** Those are Ridwan's kept images. Never bulk-delete it.

### Naming

- lowercase_snake_case for Python files and functions; lowercase-hyphens for docs and `.bat`.
- Names say what a thing **is**, never when it was made or which attempt it was. No `generator_v2.py`, no `app_final.py`.
- Generated files are named by the code, not by you: `{YYYYMMDD-HHMMSS}_{model}_{seed}_{6-hex}.png` plus an identically-named `.json`. **(The README's example filename is wrong — trust `generator._save()`.)**
- One concern per file. Delete what's dead — git history is the backup.

### Cleanup trigger

When you find a file sitting somewhere it doesn't belong — a stray PNG at the project root, a `-v2` copy of a script, an orphaned `.json` with no PNG — **say so and offer to move or delete it.** Don't quietly work around the mess and leave it for next time.

## Environment & commands

Windows 11, PowerShell, Python **3.12.10** inside `venv\`.

```powershell
# Web UI (Gradio, opens at http://127.0.0.1:7860)
.\run-ui.bat                        # or:
.\venv\Scripts\python.exe app.py

# CLI — txt2img
.\venv\Scripts\python.exe cli.py "a red fox asleep in fresh snow" --model sdxl --steps 30 --seed 42 --size 1024x1024 --n 2 --refiner

# CLI — img2img (SDXL family only)
.\venv\Scripts\python.exe cli.py img2img .\input.png "make it a watercolor painting" --strength 0.6
```

### torch is deliberately not in requirements.txt

It must come from the PyTorch **nightly cu128** index:

```powershell
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

Stable wheels have no sm_120 (Blackwell) kernels, and **every generation crashes** with `CUDA error: no kernel image is available for execution on the device`. The nightly build is already installed in `venv\`. This is written at the top of `requirements.txt` too — heed it.

## The models

All four are **non-gated — no HuggingFace token needed.** First run of any model downloads several GB (~7 GB for the SDXL-family models; FLUX pulls ~17 GB total across the GGUF transformer, T5, CLIP, and VAE).

| `--model` | HF id | Defaults | Speed | Notes |
|---|---|---|---|---|
| `sdxl` (default) | `stabilityai/stable-diffusion-xl-base-1.0` | 32 steps, CFG 7.0, 1024² | ~33 s/img | **The only model that supports `--refiner`** |
| `flux` | `Niansuh/FLUX.1-schnell` (non-gated mirror) | 4 steps, guidance 0.0, 1024² | **~7 min/img** | Best prompt adherence + readable in-image text |
| `anime` | `cagliostrolab/animagine-xl-4.0` | 30 steps, CFG 6.5, 1024² | ~21 s/img | Danbooru-tag prompting |
| `turbo` | `stabilityai/sdxl-turbo` | 4 steps, guidance 0.0, 512² | ~13 s/img | Fast drafts |

**FLUX prompts are different:** natural sentences, not comma-separated tags. Guidance stays ~0. **Negative prompts are stripped automatically** (schnell ignores them), and `--scheduler` has no effect — FLUX keeps its native FlowMatch scheduler.

## Traps that will bite you

- **`img2img` with `--model flux` always fails.** `_get_img2img_pipe()` unconditionally builds a `StableDiffusionXLImg2ImgPipeline` from the model's `hf_id` — img2img is SDXL-family only. But **both front-ends still list `flux` in the img2img model dropdown** (they populate from `config.MODELS`). It's a live trap in the UI, not a hypothetical.
- **`--refiner` is ignored** unless the model is `sdxl`. It prints one line and carries on — easy to miss in a wall of loader output.
- **Never call `.to("cuda")` when CPU offload is on.** `_apply_memory()` flags this as CRITICAL: the offload hooks manage device placement themselves, and an explicit `.to()` breaks them.
- **Don't rebuild the img2img pipe with `from_pipe`.** It was already tried. `from_pipe` doesn't carry the offload hooks across, leaving the shared modules on the CPU, which makes generation *hundreds of times* slower. The independent `from_pretrained` load is deliberate — it costs ~7 GB of RAM (fine on 32 GB) and keeps inference on the GPU. (The module docstring at the top of `generator.py` still describes the old `from_pipe` approach — that docstring is stale; the code is right.)
- **FLUX's ~7 min/image is a hardware wall, not a bug to optimize.** The Q4 GGUF transformer dequantizes to bf16 on every one of the 4 steps (~100 s/step) and the working set spills past 8 GB into shared RAM. Keeping it resident was tried: no faster, peaks ~9.9 GB. The two real fixes — a bitsandbytes NF4 transformer, or running FLUX under ComfyUI — are documented in the README and **neither is wired in.** Don't spend a session re-litigating this.
- **The Gallery tab's Delete button permanently unlinks the PNG and its `.json` sidecar** — no confirmation, no trash. If you're driving the UI to test something, **do not click it.**

## Hard rules

- Don't add `torch`/`torchvision` to `requirements.txt`.
- Don't pip-install into the system Python — use `venv\Scripts\python.exe -m pip`.
- Don't create a `.venv\`. The venv is `venv\`.
- Don't `.to("cuda")` a pipeline that has offload enabled.
- Don't offer `flux` as an img2img option in any new surface you build — fix the dropdown or reject it with a clear error.
- Don't delete anything in `outputs/` without asking. Those are kept images.
- Don't try to make FLUX fast. Use `sdxl` when speed matters.
- Don't run a batch generation "just to check" — every image costs real GPU minutes.

## Which tool for which job

- **`image-gen` skill** — the right way to generate an image on request. It picks the model, expands the prompt, stages to `.tmp/image-gen/`, and only saves on request. Use it instead of hand-rolling a `cli.py` call.
- **`unattended-power` skill** — before a long batch or a FLUX run, so the machine doesn't sleep mid-generation.
- **`systematic-debugging` skill** — CUDA/OOM/device errors. The traceback is rarely the root cause here.
- **`python-reviewer` / `code-reviewer` agent** — after a substantive change to `generator.py`. There are **no tests at all** in this project; review is the only safety net.

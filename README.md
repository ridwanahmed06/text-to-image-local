# Local Text-to-Image Generator

## What It Does

This is a **100% local, free text-to-image generator** that runs entirely on your own GPU — no paid APIs, no cloud services. It uses Hugging Face's `diffusers` library to generate images from text prompts using **four selectable models** (SDXL, FLUX, an anime finetune, and a fast draft model).

**Two main features:**
- **Text to Image (txt2img):** Write a prompt, get a PNG back.
- **Image to Image (img2img):** Upload an image and describe how you want to change it — the AI reimagines it for you.

**Two ways to use it:**
- Command-line tool (`cli.py`) for quick generations.
- Web UI (`app.py`) — a browser interface with a gallery of past outputs.

## Models

Pick one with `--model`. Default is `sdxl`.

| `--model` | What it's for | Defaults | Speed (RTX 5060) |
|-----------|---------------|----------|------------------|
| `sdxl` | General realism, photos, the all-round default | 32 steps, CFG 7, 1024² | ~33 s/img |
| `flux` | Best prompt adherence + **readable in-image text** (signs, posters) | 4 steps, guidance 0, 1024² | **~7 min/img** on 8 GB (see notes) |
| `anime` | Anime / manga / illustration (Animagine XL 4.0, danbooru tags) | 30 steps, CFG 6.5, 1024² | ~21 s/img |
| `turbo` | Fast 512² drafts / quick iteration | 4 steps, guidance 0, 512² | ~13 s/img |

`sdxl`, `anime`, and `turbo` are SDXL-family pipelines. `flux` is FLUX.1-schnell, quantized to fit the 8 GB card — see **FLUX notes** below.

### FLUX notes (`--model flux`)

FLUX.1-schnell (Apache-2.0) gives the best prompt-following and is the only model that reliably renders **text inside the image**. To fit 8 GB VRAM it runs quantized:

- **Transformer:** pre-quantized GGUF Q4 (`city96/FLUX.1-schnell-gguf`), loaded via diffusers.
- **T5 text encoder:** quantized to fp8 with `optimum-quanto`, then **cached to `.flux_t5_fp8/`** so it only quantizes once (saves ~20–30 s on later runs).
- **Base components** (CLIP/VAE/tokenizers): pulled from the non-gated mirror `Niansuh/FLUX.1-schnell` — **no Hugging Face token or login needed.**

Prompt FLUX differently: write **natural sentences**, not comma-separated tags, put any in-image words in `"quotes"`, keep guidance low, and leave the negative prompt empty (FLUX ignores it — the generator strips it automatically).

**Speed reality on 8 GB:** FLUX is **~7 minutes per image** here, and that's a hardware wall, not a tuning bug. The Q4 GGUF transformer dequantizes to bf16 on every one of the 4 denoise steps (~100 s/step), and the dequantized working set exceeds 8 GB so it spills to shared system RAM. Offload vs. keeping the transformer resident makes no speed difference (both ~7 min; resident peaks ~9.9 GB, offload ~7.5 GB, so offload is used). The T5 cache trims cold-start but generation dominates.

**Want fast FLUX on 8 GB?** Two real options, neither wired in here: (1) a **bitsandbytes NF4** transformer (fused 4-bit kernels avoid the per-step dequant blow-up — but bitsandbytes on the Blackwell sm_120 card is an install gamble), or (2) run FLUX in **ComfyUI**, which has optimized GGUF kernels and tiling tuned for low-VRAM cards. For everyday use, `sdxl` (33 s) is the better default; reach for `flux` only when you specifically need its text/adherence and can wait.

## Requirements

**GPU:** NVIDIA RTX 5060 (8 GB VRAM) or compatible NVIDIA GPU with Blackwell or newer architecture.

**Software:**
- Windows 11, Python 3.12
- A local virtual environment (`.venv/`) — already set up.

## Setup & Activating the Virtual Environment

The venv is ready to go. Activate it in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, you can run Python directly instead:

```powershell
.\venv\Scripts\python.exe cli.py "your prompt here"
```

Once activated, the prompt shows `(venv)` and you can use `python` and `pip` normally.

## Verify the GPU

Before generating your first image, make sure CUDA is working. Run:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_capability(0))"
```

You should see output like:
```
2.6.0.dev... (or similar nightly version)
True
NVIDIA RTX 5060
(12, 0)
```

**The compute capability MUST be `(12, 0)`.** This confirms the GPU driver and PyTorch NIGHTLY build are working.

### Why NIGHTLY PyTorch?

The RTX 5060 is new (Blackwell architecture, compute capability sm_120). Stable PyTorch wheels don't include kernels for sm_120 yet. With a stable PyTorch build, generation crashes with "no kernel image is available for execution."

The NIGHTLY build for CUDA 12.8 fixes this. **Do NOT install stable/released PyTorch** — it won't work. The nightly build is already installed in the venv.

## Using the Command Line

Run the CLI with `python cli.py`. Type `python cli.py --help` to see all options.

### Text to Image (txt2img)

Generate images from a text prompt:

```powershell
python cli.py "a red fox asleep in fresh snow at golden hour, cinematic" --model sdxl --scheduler dpmpp_2m_k --steps 30 --guidance 7 --seed 42 --size 1024x1024 --n 2 --refiner
```

**What this does:**
- `"a red fox..."` — your prompt.
- `--model sdxl` — which model: `sdxl` (default, realism), `flux` (best text/adherence), `anime` (illustration), or `turbo` (fast 512² drafts). See the **Models** section above.
- `--scheduler dpmpp_2m_k` — sampling algorithm (see below for other options).
- `--steps 30` — more steps = higher quality but slower. Turbo works with ~4 steps; SDXL base typically needs 25–50.
- `--guidance 7` — how closely the AI follows your prompt (1–20, higher = stricter).
- `--seed 42` — for reproducibility. Use `-1` for random.
- `--size 1024x1024` — output resolution. SDXL works best at 1024×1024.
- `--n 2` — generate 2 images at once.
- `--refiner` — (optional) apply SDXL's refiner model for extra polish (slower).

**Available schedulers:** `euler`, `euler_a`, `dpmpp_2m`, `dpmpp_2m_k`, `ddim`.

### Image to Image (img2img)

Transform an existing image:

```powershell
python cli.py img2img ./input.png "make it a watercolor painting" --strength 0.6 --steps 30 --seed 7
```

- `./input.png` — path to your input image.
- `"make it a watercolor..."` — what you want to change.
- `--strength 0.6` — how much to change it (0 = no change, 1 = full regeneration). Lower = more faithful to the original.
- Other flags (steps, seed, guidance, etc.) work the same as txt2img.

### Turbo for Speed

SDXL-Turbo is super fast (3 seconds, 512×512) but lower quality:

```powershell
python cli.py "a neon city street in the rain" --model turbo
```

## Using the Web UI

Start the server:

```powershell
python app.py
```

Open your browser to **`http://127.0.0.1:7860`** (local machine only — no internet sharing).

**Three tabs:**
1. **Text to Image** — write prompts, adjust settings, generate. Same controls as the CLI.
2. **Image to Image** — upload an image, describe the change you want.
3. **Gallery** — browse all images you've ever generated. Click any image to see and reload its original settings (great for tweaking and re-generating).

## Where Images Go

Every image is saved as a **timestamped PNG** in the `./outputs` folder:

```
outputs/
  20260607_143025_001.png
  20260607_143025_001.json
  20260607_143026_002.png
  20260607_143026_002.json
  ...
```

**Each PNG also has metadata built in:**
- Prompt, negative prompt, model, scheduler, steps, guidance, seed, size.
- For img2img: strength and the source image filename.

**Alongside each PNG is a `.json` file** with the same settings in plain text. This means **any image is fully reproducible** — just re-run with the same seed and settings and you get the identical result.

## Memory Settings

The RTX 5060 has only 8 GB VRAM, but SDXL needs much more. The solution: **model weights stream from system RAM (32 GB) to the GPU on demand.** This is managed in `config.py`:

### CPU_OFFLOAD (default: True)

Keeps most weights in RAM and pulls them to the GPU as needed. **Leave this on.** It's the strategy that makes SDXL fit in 8 GB.

### SEQUENTIAL_OFFLOAD (default: False)

The extreme low-VRAM fallback. Only flip this to `True` if you still hit out-of-memory errors. It's much slower but uses even less VRAM.

### Other Memory-Savers (Already On)

- **ATTENTION_SLICING** — splits attention operations into chunks.
- **VAE_TILING** — tiles VAE encoding/decoding.
- **VAE_SLICING** — slices VAE operations.

### If You Run Out of Memory

In order of trying:
1. **Lower the image size** (e.g., `--size 768x768` instead of 1024).
2. **Reduce the number of images** (`--n 1` instead of 2).
3. **Set `SEQUENTIAL_OFFLOAD = True`** in `config.py` and retry.

Peak VRAM for SDXL at 1024×1024 is about 5.8 GB — well within the 8 GB card.

## Expected Generation Speeds

Measured on the RTX 5060, after the model is loaded:

- **turbo** (512×512, 4 steps): ~13 seconds per image (incl. load).
- **sdxl** (1024×1024, 32 steps): ~33 seconds per image.
- **anime** (1024×1024, 30 steps): ~21 seconds per image.
- **flux** (1024×1024, 4 steps): **~7 minutes per image** — the Q4 transformer dequantizes every step and the working set spills past 8 GB. Peak VRAM ~7.5 GB (offload). Not a bug; see the FLUX notes above.
- **sdxl + refiner**: a bit longer (adds a second refinement pass).
- **img2img** (SDXL, strength 0.6): ~16 seconds per image.

First generation of each model is slower due to compilation overhead, but subsequent generations are consistent.

## First Run & Model Downloads

The first time you use a model, it downloads from Hugging Face:

- **sdxl** (SDXL base): ~7 GB
- **turbo** (SDXL-Turbo): ~7 GB
- **anime** (Animagine XL 4.0): ~7 GB
- **flux**: ~7 GB GGUF transformer + ~9.5 GB T5 + small CLIP/VAE (~17 GB total)
- **SDXL refiner** (optional, `--refiner`): ~6 GB

**This is a one-time download per model.** After that, the weights are cached locally and the generator works fully offline — **no login or API key needed** (all models, including FLUX, use non-gated repos).

## License

- **SDXL / Turbo / refiner** and **Animagine XL 4.0** (anime): CreativeML OpenRAIL — fine for personal use.
- **FLUX.1-schnell**: Apache-2.0 (the most permissive of the set).

All models here are non-gated, so no Hugging Face token or license click-through is required.

---

**Ready to go.** Activate the venv, verify the GPU, and generate your first image!

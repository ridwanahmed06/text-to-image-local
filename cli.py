"""
cli.py — Command-line front end for the local text-to-image generator.

Two modes:

  txt2img (default — no subcommand):
      python cli.py "a red fox asleep in fresh snow at golden hour, cinematic" \
          --model sdxl --scheduler dpmpp_2m_k --steps 30 --guidance 7 \
          --seed 42 --size 1024x1024 --n 2 --refiner

  img2img (subcommand):
      python cli.py img2img ./input.png "make it a watercolor painting" \
          --strength 0.6 --steps 30 --seed 7

Both wrap the engine in generator.py and print a per-image report with the
actual seed used (read from manager.last_metadata).
"""

import argparse
import sys

import config
import generator


TXT2IMG_EXAMPLE = (
    'python cli.py "a red fox asleep in fresh snow at golden hour, cinematic" '
    "--model sdxl --scheduler dpmpp_2m_k --steps 30 --guidance 7 "
    "--seed 42 --size 1024x1024 --n 2 --refiner"
)

IMG2IMG_EXAMPLE = (
    'python cli.py img2img ./input.png "make it a watercolor painting" '
    "--strength 0.6 --steps 30 --seed 7"
)


# ---------------------------------------------------------------------------
# Shared option helpers
# ---------------------------------------------------------------------------

def _add_common_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by both txt2img and img2img."""
    parser.add_argument(
        "--model",
        choices=list(config.MODELS.keys()),
        default=config.DEFAULT_MODEL,
        help=f"Which model to use. Default: {config.DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--scheduler",
        choices=list(config.SCHEDULERS.keys()),
        default=config.DEFAULT_SCHEDULER,
        help=f"Sampling scheduler. Default: {config.DEFAULT_SCHEDULER}",
    )
    parser.add_argument(
        "--steps", type=int, default=None, metavar="N",
        help="Number of denoising steps. Defaults to the model's built-in value.",
    )
    parser.add_argument(
        "--guidance", type=float, default=None, metavar="SCALE",
        help="Guidance scale (CFG). Defaults to the model's built-in value.",
    )
    parser.add_argument(
        "--seed", type=int, default=-1,
        help="RNG seed for reproducibility. Use -1 for a random seed (default).",
    )
    parser.add_argument(
        "--n", "--num-images", dest="num_images", type=int, default=1, metavar="N",
        help="How many images to generate. Default: 1",
    )
    parser.add_argument(
        "--negative", type=str, default=None, metavar="TEXT",
        help=(
            "Negative prompt. Defaults to DEFAULT_NEGATIVE from config.py when "
            "omitted. Ignored by --model flux (FLUX disregards negatives)."
        ),
    )


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def build_txt2img_parser() -> argparse.ArgumentParser:
    """Return the parser for the default (txt2img) mode."""
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description=(
            "Generate images from a text prompt using a local Stable Diffusion "
            "model. Run 'python cli.py img2img -h' for image-to-image mode."
        ),
        epilog=f"Examples:\n  {TXT2IMG_EXAMPLE}\n  {IMG2IMG_EXAMPLE}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("prompt", type=str, help="Text prompt describing the image.")
    _add_common_options(parser)
    parser.add_argument(
        "--size", type=str, default=None, metavar="WxH",
        help='Output resolution, e.g. "1024x1024". Defaults to the model\'s native size.',
    )
    parser.add_argument(
        "--refiner", action="store_true",
        help="Enable the SDXL refiner pass (only meaningful when --model sdxl).",
    )
    return parser


def build_img2img_parser() -> argparse.ArgumentParser:
    """Return the parser for the img2img subcommand."""
    parser = argparse.ArgumentParser(
        prog="cli.py img2img",
        description="Transform an existing image toward a text prompt (SDXL img2img).",
        epilog=f"Example:\n  {IMG2IMG_EXAMPLE}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("init_image", type=str, help="Path to the input image.")
    parser.add_argument("prompt", type=str, help="Text prompt to steer the transformation.")
    _add_common_options(parser)
    parser.add_argument(
        "--strength", type=float, default=0.6, metavar="0-1",
        help="How much to change the input (0 = barely, 1 = almost ignore it). Default: 0.6",
    )
    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_size(size_str: str) -> tuple[int, int]:
    """Parse a "WxH" string into (width, height) ints; exit(2) on bad format."""
    try:
        parts = size_str.lower().split("x")
        if len(parts) != 2:
            raise ValueError("expected exactly one 'x' separator")
        width, height = int(parts[0]), int(parts[1])
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive integers")
        return width, height
    except ValueError as exc:
        print(
            f"Error: --size must be in the format WxH (e.g. 1024x1024). Got: {size_str!r}\n"
            f"Details: {exc}",
            file=sys.stderr,
        )
        sys.exit(2)


def _report(results) -> None:
    """Print a per-image report with the actual seed used."""
    print("-" * 60)
    metadata = generator.manager.last_metadata
    for i, (_image, png_path) in enumerate(results):
        print(f"  [{i + 1}] Saved : {png_path}")
        print(f"       Seed  : {metadata[i]['seed']}")
    print("-" * 60)
    print(f"\nDone — {len(results)} image(s) written to {config.OUTPUT_DIR}\n")


def _run(generate_call) -> None:
    """Run a generation callable with shared error handling."""
    try:
        results = generate_call()
    except generator.OutOfVRAMError as exc:
        print(f"\nOut of VRAM: {exc}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError as exc:
        print(f"\nInput image not found: {exc}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nCancelled by user.", file=sys.stderr)
        sys.exit(130)
    _report(results)


# ---------------------------------------------------------------------------
# Mode runners
# ---------------------------------------------------------------------------

def run_txt2img(argv) -> None:
    args = build_txt2img_parser().parse_args(argv)

    width, height = (None, None)
    if args.size is not None:
        width, height = parse_size(args.size)

    seed_display = args.seed if args.seed != -1 else "random"
    print(
        f"\n[txt2img] {args.num_images} image(s) | model={args.model} | "
        f"scheduler={args.scheduler} | steps={args.steps or 'default'} | "
        f"guidance={args.guidance if args.guidance is not None else 'default'} | "
        f"seed={seed_display} | size={args.size or 'default'} | refiner={args.refiner}\n"
        f'Prompt: "{args.prompt}"\n'
    )

    _run(lambda: generator.manager.generate(
        prompt=args.prompt,
        negative_prompt=args.negative,
        model=args.model,
        scheduler=args.scheduler,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        width=width,
        height=height,
        num_images=args.num_images,
        use_refiner=args.refiner,
    ))


def run_img2img(argv) -> None:
    args = build_img2img_parser().parse_args(argv)

    seed_display = args.seed if args.seed != -1 else "random"
    print(
        f"\n[img2img] {args.num_images} image(s) | model={args.model} | "
        f"scheduler={args.scheduler} | strength={args.strength} | "
        f"steps={args.steps or 'default'} | "
        f"guidance={args.guidance if args.guidance is not None else 'default'} | "
        f"seed={seed_display}\n"
        f'Source: {args.init_image}\nPrompt: "{args.prompt}"\n'
    )

    _run(lambda: generator.manager.generate_img2img(
        image=args.init_image,
        prompt=args.prompt,
        negative_prompt=args.negative,
        model=args.model,
        scheduler=args.scheduler,
        steps=args.steps,
        guidance=args.guidance,
        strength=args.strength,
        seed=args.seed,
        num_images=args.num_images,
    ))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Dispatch to img2img when the first arg is the 'img2img' subcommand,
    otherwise run the default txt2img mode."""
    argv = sys.argv[1:]
    if argv and argv[0] == "img2img":
        run_img2img(argv[1:])
    else:
        run_txt2img(argv)


if __name__ == "__main__":
    main()

import argparse
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zeroreg.full_resolution import load_parameters, run_pair


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ZeroReg on one image pair.")
    parser.add_argument("--source", required=True, type=Path, help="Path to source image.")
    parser.add_argument("--target", required=True, type=Path, help="Path to target image.")
    parser.add_argument("--output", default=Path("zeroreg_result.npz"), type=Path)
    parser.add_argument("--config", default=ROOT / "zeroreg_params" / "default_zeroreg.json", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overlay-width", default=1024, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_prefix = args.output.with_suffix("")
    registration_parameters = load_parameters(args.config)
    summary = run_pair(
        source_path=args.source,
        target_path=args.target,
        output_prefix=output_prefix,
        registration_parameters=registration_parameters,
        device_override=args.device,
        overlay_width=args.overlay_width,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(summary["transform_file"], args.output)
    print(f"Saved: {args.output}")
    print(f"Registered image: {summary['registered_image']}")
    print(f"Overlay before: {summary['overlay_before']}")
    print(f"Overlay after: {summary['overlay_after']}")
    print(f"Summary: {summary['summary_file']}")
    print(f"Num matches: {summary['num_matches']}")


if __name__ == "__main__":
    main()

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from zeroreg.full_resolution import run_registration


def parse_args(args: Iterable) -> dict:
    parser = argparse.ArgumentParser(description="ZeroReg arguments")
    parser.add_argument("--srcp", dest="source_path", type=Path, required=True, help="Path to the source image")
    parser.add_argument("--trgp", dest="target_path", type=Path, required=True, help="Path to the target image")
    parser.add_argument("--out", dest="output_path", type=Path, required=True, help="Path to the output folder")

    default_params = Path(__file__).resolve().parents[1] / "zeroreg_params" / "default_zeroreg.json"
    parser.add_argument("--params", dest="registration_parameters_path", type=Path, default=default_params)
    parser.add_argument("--exp", dest="case_name", type=str, default="WSI_Registration")
    parser.add_argument("--sdf", dest="save_displacement_field", action="store_true")
    parser.add_argument("--cpt", dest="copy_target", action="store_true")
    parser.add_argument("--dtmp", dest="delete_temporary_results", action="store_true")
    parser.add_argument("--temp", dest="temporary_path", type=Path, default=None)
    return vars(parser.parse_args(args))


if __name__ == "__main__":
    run_registration(**parse_args(sys.argv[1:]))

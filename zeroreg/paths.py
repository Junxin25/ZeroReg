import os
from pathlib import Path
from typing import Union


ZEROREG_ROOT = Path(__file__).resolve().parents[1]

SUPERPOINT_WEIGHTS = Path(
    os.environ.get("ZEROREG_SUPERPOINT_WEIGHTS", ZEROREG_ROOT / "weights" / "superpoint_v1.pth")
).expanduser()
SUPERGLUE_WEIGHTS = Path(
    os.environ.get("ZEROREG_SUPERGLUE_WEIGHTS", ZEROREG_ROOT / "weights" / "superglue_outdoor.pth")
).expanduser()


def resolve_project_path(path_value: Union[str, Path]) -> Path:
    """Resolve absolute paths, user paths, or paths relative to ZeroReg root."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return ZEROREG_ROOT / path


import json
import logging
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from .alignment import perform_registration
from .config import default_zeroreg_params
from .nonrigid import instance_optimization_nonrigid_registration
from .paths import ZEROREG_ROOT, resolve_project_path


Image.MAX_IMAGE_PIXELS = None

ZEROREG_INITIAL_REGISTRATION_ROOT = Path(__file__).resolve().parent / "zeroreg_initial_registration"


def _load_zeroreg_initial_registration_modules():
    root = str(ZEROREG_INITIAL_REGISTRATION_ROOT)
    registration_root = str(ZEROREG_INITIAL_REGISTRATION_ROOT / "zeroreg_registration")
    for path in [registration_root, root]:
        if path not in sys.path:
            sys.path.insert(0, path)

    for name in list(sys.modules):
        if name in {"zeroreg_utils", "zeroreg_networks", "zeroreg_paths", "zeroreg_registration", "zeroreg_building_blocks"}:
            del sys.modules[name]
        elif name.startswith(("zeroreg_utils.", "zeroreg_networks.", "zeroreg_paths.", "zeroreg_registration.", "zeroreg_building_blocks.")):
            del sys.modules[name]

    from zeroreg_registration import initial_alignment_methods as initial_alignment_methods
    from zeroreg_utils import warping as zeroreg_warping

    return initial_alignment_methods, zeroreg_warping


def load_parameters(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_parameters(registration_parameters: dict) -> Tuple[dict, dict]:
    if "initial_registration_params" in registration_parameters:
        return (
            dict(registration_parameters.get("initial_registration_params", {})),
            dict(registration_parameters.get("preprocessing_params", {})),
        )
    return dict(registration_parameters), {}


def _normalize_extension(extension: Optional[str], fallback: str = ".tiff") -> str:
    if not extension:
        return fallback
    return extension if extension.startswith(".") else "." + extension


def _resize_image(image: Image.Image, scale: float) -> Image.Image:
    if abs(scale - 1.0) < 1e-8:
        return image.copy()
    width, height = image.size
    size = (max(8, int(round(width * scale))), max(8, int(round(height * scale))))
    return image.resize(size, Image.BILINEAR)


def preprocess_array(image: Image.Image, preprocessing: Optional[dict] = None) -> np.ndarray:
    preprocessing = preprocessing or {}
    array = np.asarray(image.convert("L"), dtype=np.float32)

    if preprocessing.get("normalization", True):
        arr_min = float(array.min())
        arr_max = float(array.max())
        if arr_max > arr_min:
            array = (array - arr_min) / (arr_max - arr_min)
        else:
            array = np.zeros_like(array, dtype=np.float32)
    elif array.max() > 1.0:
        array = array / 255.0

    if preprocessing.get("clahe", False):
        array_u8 = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        array = clahe.apply(array_u8).astype(np.float32) / 255.0

    if preprocessing.get("flip_intensity", False):
        array = 1.0 - array

    return array.astype(np.float32)


def resize_array_for_registration(array: np.ndarray, registration_size: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    height, width = array.shape[:2]
    scale = registration_size / max(width, height)
    size = (max(8, int(round(width * scale))), max(8, int(round(height * scale))))
    resized = cv2.resize(array, size, interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32), size


def resize_for_registration(image: Image.Image, registration_size: int) -> Tuple[Image.Image, Tuple[int, int]]:
    width, height = image.size
    scale = registration_size / max(width, height)
    resized_size = (max(8, int(round(width * scale))), max(8, int(round(height * scale))))
    return image.resize(resized_size, Image.BILINEAR), resized_size


def scaled_transform_to_full_resolution(
    transform: np.ndarray,
    source_size: Tuple[int, int],
    target_size: Tuple[int, int],
    source_registration_size: Tuple[int, int],
    target_registration_size: Tuple[int, int],
) -> np.ndarray:
    source_scale = np.array(
        [
            [source_registration_size[0] / source_size[0], 0.0, 0.0],
            [0.0, source_registration_size[1] / source_size[1], 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    target_scale = np.array(
        [
            [target_registration_size[0] / target_size[0], 0.0, 0.0],
            [0.0, target_registration_size[1] / target_size[1], 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    transform_h = np.eye(3, dtype=np.float64)
    transform_h[: transform.shape[0], : transform.shape[1]] = transform
    full_transform = np.linalg.inv(source_scale) @ transform_h @ target_scale
    return full_transform[:2, :]


def make_overlay(source: Image.Image, target: Image.Image, width: int = 1024) -> Image.Image:
    target_width, target_height = target.size
    thumb_size = (width, max(1, int(round(width * target_height / target_width))))
    source_thumb = source.convert("L").resize(thumb_size, Image.BILINEAR)
    target_thumb = target.convert("L").resize(thumb_size, Image.BILINEAR)
    return Image.merge("RGB", (source_thumb, target_thumb, Image.new("L", thumb_size, 0)))


def build_zeroreg_params(initial_params: dict, device_override: Optional[str] = None) -> dict:
    params = default_zeroreg_params()
    params.update(
        {
            "device": initial_params.get("device", params["device"]),
            "registration_size": initial_params.get("registration_size", params["registration_size"]),
            "transform_type": initial_params.get("transform_type", params["transform_type"]),
            "keypoint_threshold": initial_params.get("keypoint_threshold", params["keypoint_threshold"]),
            "match_threshold": initial_params.get("match_threshold", params["match_threshold"]),
            "sinkhorn_iterations": initial_params.get("sinkhorn_iterations", params["sinkhorn_iterations"]),
            "max_keypoints": initial_params.get("max_keypoints", params["max_keypoints"]),
            "nms_radius": initial_params.get("nms_radius", params["nms_radius"]),
            "descriptor_dim": initial_params.get("descriptor_dim", params["descriptor_dim"]),
            "min_matches": initial_params.get("min_matches", params["min_matches"]),
            "show": initial_params.get("show", params["show"]),
            "echo": initial_params.get("echo", params["echo"]),
            "return_num_matches": True,
        }
    )

    if "superpoint_weights_path" in initial_params:
        params["superpoint_weights_path"] = str(resolve_project_path(initial_params["superpoint_weights_path"]))
    if "superglue_weights_path" in initial_params:
        params["superglue_weights_path"] = str(resolve_project_path(initial_params["superglue_weights_path"]))
    if device_override is not None:
        params["device"] = device_override
    if str(params.get("device", "")).startswith("cuda") and not torch.cuda.is_available():
        params["device"] = "cpu"
    return params


def _array_to_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(array * 255.0, 0, 255).astype(np.uint8))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _save_affine_displacement_field(transform: np.ndarray, target_size: Tuple[int, int], path: Path) -> None:
    width, height = target_size
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    src_x = transform[0, 0] * xs + transform[0, 1] * ys + transform[0, 2]
    src_y = transform[1, 0] * xs + transform[1, 1] * ys + transform[1, 2]
    field = np.stack([src_x - xs, src_y - ys], axis=-1).astype(np.float32)

    header = "\n".join(
        [
            "ObjectType = Image",
            "NDims = 2",
            f"DimSize = {width} {height}",
            "ElementNumberOfChannels = 2",
            "ElementType = MET_FLOAT",
            "ElementDataFile = LOCAL",
            "",
        ]
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(field.tobytes(order="C"))


def _save_dense_displacement_field(field: np.ndarray, target_size: Tuple[int, int], path: Path) -> None:
    width, height = target_size
    if field.shape != (height, width, 2):
        raise ValueError(f"Dense displacement field must have shape {(height, width, 2)}, got {field.shape}")

    header = "\n".join(
        [
            "ObjectType = Image",
            "NDims = 2",
            f"DimSize = {width} {height}",
            "ElementNumberOfChannels = 2",
            "ElementType = MET_FLOAT",
            "ElementDataFile = LOCAL",
            "",
        ]
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(field.astype(np.float32).tobytes(order="C"))


def _array_to_tensor(array: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0).float().to(device)


def _tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().cpu().numpy()
    if array.ndim == 4:
        array = array[0, 0]
    elif array.ndim == 3:
        array = array[0]
    return _array_to_image(array)


def _transform_to_list(transform) -> list:
    if isinstance(transform, torch.Tensor):
        return transform.detach().cpu().numpy().tolist()
    return np.asarray(transform).tolist()


class ZeroReg_FullResolution:
    def __init__(self, registration_parameters: dict):
        self.registration_parameters = dict(registration_parameters)
        requested_device = self.registration_parameters.get("device", "cpu")
        if str(requested_device).startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        self.registration_parameters["device"] = requested_device
        self.device = requested_device
        self.echo = bool(self.registration_parameters.get("echo", False))
        self.case_name = self.registration_parameters.get("case_name", "WSI_Registration")
        self.logging_path = self.registration_parameters.get("logging_path")
        self.logger = None
        if self.logging_path is not None:
            self.logger = logging.getLogger(f"zeroreg.{self.case_name}.{id(self)}")
            self.logger.setLevel(logging.DEBUG)
            self.logger.handlers.clear()
            self.logger.addHandler(logging.FileHandler(self.logging_path))

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.info(message)
        if self.echo:
            print(message)

    def load_images(self) -> None:
        loading_params = self.registration_parameters.get("loading_params", {})
        source_ratio = float(loading_params.get("source_resample_ratio", 1.0))
        target_ratio = float(loading_params.get("target_resample_ratio", 1.0))
        pad_value = float(loading_params.get("pad_value", 0.0))

        start_time = time.time()
        self.source_original = Image.open(self.source_path).convert("L")
        self.target_original = Image.open(self.target_path).convert("L")
        self.source = _resize_image(self.source_original, source_ratio)
        self.target = _resize_image(self.target_original, target_ratio)
        self.padding_params = {
            "source_resample_ratio": source_ratio,
            "target_resample_ratio": target_ratio,
            "pad_value": pad_value,
            "source_original_size": list(self.source_original.size),
            "target_original_size": list(self.target_original.size),
            "source_working_size": list(self.source.size),
            "target_working_size": list(self.target.size),
        }
        self._log("Image loading finished.")
        self._log(f"Source shape: {self.source.size}")
        self._log(f"Target shape: {self.target.size}")
        self._log(f"Loading time: {time.time() - start_time} seconds.")

    def run_prepreprocessing(self) -> None:
        start_time = time.time()
        self.preprocessing_params = self.registration_parameters.get("preprocessing_params", {})
        self.pre_source = preprocess_array(self.source, self.preprocessing_params)
        self.pre_target = preprocess_array(self.target, self.preprocessing_params)
        self.postprocessing_params = {
            "initial_resampling": bool(self.preprocessing_params.get("initial_resampling", True)),
            "initial_resolution": self.preprocessing_params.get("initial_resolution"),
            "source_working_size": list(self.source.size),
            "target_working_size": list(self.target.size),
        }
        self.padding_params.update(self.postprocessing_params)
        self.preprocessing_time = time.time() - start_time
        self.current_transform = np.eye(3, dtype=np.float64)[:2, :]
        self.num_matches = 0
        self._log("Preprocessing finished.")
        self._log(f"Preprocessed source shape: {self.pre_source.shape}")
        self._log(f"Preprocessed target shape: {self.pre_target.shape}")
        self._log(f"Preprocessing time: {self.preprocessing_time} seconds.")

    def save_preprocessing(self) -> None:
        if not self.preprocessing_params.get("save_results", False):
            return
        save_dir = self.save_path / self.case_name / "Preprocessing"
        save_dir.mkdir(parents=True, exist_ok=True)
        extension = _normalize_extension(self.registration_parameters.get("saving_params", {}).get("extension"), ".jpg")
        _array_to_image(self.pre_source).save(save_dir / f"source{extension}")
        _array_to_image(self.pre_target).save(save_dir / f"target{extension}")
        _write_json(save_dir / "postprocessing_params.json", self.postprocessing_params)
        self._log("Preprocessing saved.")

    def run_initial_registration(self) -> None:
        self.initial_registration_params = self.registration_parameters.get("initial_registration_params", {})
        if not self.registration_parameters.get("run_initial_registration", True):
            self.initial_transform = torch.eye(3, device=self.device)[0:2, :].unsqueeze(0)
            self.initial_displacement_field = None
            self.current_transform = self.initial_transform
            self.current_affine_transform = np.eye(3, dtype=np.float64)[:2, :]
            self.current_transform_type = "affine"
            self.initial_registration_time = 0.0
            return

        start_time = time.time()
        zeroreg_initial_alignment, zeroreg_warping = _load_zeroreg_initial_registration_modules()
        initial_function = self.initial_registration_params.get("initial_registration_function", "zeroreg_initial_alignment")
        initial_registration_function = zeroreg_initial_alignment.get_function(initial_function)
        params = dict(self.initial_registration_params)
        params["device"] = self.device
        params.setdefault("echo", self.echo)
        params.setdefault("show", False)

        self.pre_source_tensor = _array_to_tensor(self.pre_source, self.device)
        self.pre_target_tensor = _array_to_tensor(self.pre_target, self.device)
        initial_result = initial_registration_function(self.pre_source_tensor, self.pre_target_tensor, params)
        if isinstance(initial_result, tuple):
            self.initial_transform = initial_result[0]
            self.num_matches = int(initial_result[1])
        else:
            self.initial_transform = initial_result
            self.num_matches = 0

        self.initial_displacement_field = zeroreg_warping.tc_transform_to_tc_df(
            self.initial_transform,
            self.pre_source_tensor.size(),
        )
        self.current_transform = self.initial_transform
        self.current_displacement_field = self.initial_displacement_field
        self.current_transform_type = "affine"
        affine_working = zeroreg_warping.theta2affine(
            self.initial_transform[0].detach().cpu(),
            (self.pre_source_tensor.size(2), self.pre_source_tensor.size(3)),
        )
        self.current_affine_transform = scaled_transform_to_full_resolution(
            affine_working,
            self.source_original.size,
            self.target_original.size,
            self.source.size,
            self.target.size,
        )
        self.source_registration_size = self.source.size
        self.target_registration_size = self.target.size
        self.initial_registration_time = time.time() - start_time
        self._log("Initial registration finished.")
        self._log(f"Initial registration time: {self.initial_registration_time} seconds.")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def save_initial_registration(self) -> None:
        if not self.initial_registration_params.get("save_results", False):
            return
        save_dir = self.save_path / self.case_name / "Initial_Registration"
        self._save_stage_results(save_dir, self.current_transform, self.initial_registration_time)
        self._log("Initial alignment saved.")

    def run_nonrigid_registration(self) -> None:
        if not self.registration_parameters.get("run_nonrigid_registration", False):
            self.nonrigid_registration_time = 0.0
            self.nonrigid_registration_stats = {}
            return
        start_time = time.time()
        self.nonrigid_registration_params = self.registration_parameters.get("nonrigid_registration_params", {})
        nonrigid_function = self.nonrigid_registration_params.get(
            "nonrigid_registration_function",
            "instance_optimization_nonrigid_registration",
        )
        if nonrigid_function != "instance_optimization_nonrigid_registration":
            raise ValueError(f"Unsupported nonrigid_registration_function: {nonrigid_function}")

        if not hasattr(self, "pre_source_tensor"):
            self.pre_source_tensor = _array_to_tensor(self.pre_source, self.device)
        if not hasattr(self, "pre_target_tensor"):
            self.pre_target_tensor = _array_to_tensor(self.pre_target, self.device)
        if not hasattr(self, "current_displacement_field") or self.current_displacement_field is None:
            _, zeroreg_warping = _load_zeroreg_initial_registration_modules()
            identity_transform = torch.eye(3, device=self.device)[0:2, :].unsqueeze(0)
            self.current_displacement_field = zeroreg_warping.tc_transform_to_tc_df(
                identity_transform,
                self.pre_source_tensor.size(),
            )

        params = dict(self.nonrigid_registration_params)
        params["device"] = self.device
        params.setdefault("echo", self.echo)
        self.current_displacement_field, self.nonrigid_warped_tensor, self.nonrigid_registration_stats = (
            instance_optimization_nonrigid_registration(
                self.pre_source_tensor,
                self.pre_target_tensor,
                self.current_displacement_field,
                params,
            )
        )
        self.nonrigid_transform = self.current_displacement_field
        self.current_transform = self.nonrigid_transform
        self.current_transform_type = "nonrigid"
        self.nonrigid_registration_time = time.time() - start_time
        self._log("Nonrigid registration finished.")
        self._log(f"Nonrigid registration time: {self.nonrigid_registration_time} seconds.")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def save_nonrigid_registration(self) -> None:
        params = self.registration_parameters.get("nonrigid_registration_params", {})
        if not params.get("save_results", False):
            return
        save_dir = self.save_path / self.case_name / "Nonrigid_Registration"
        self._save_stage_results(save_dir, self.current_transform, self.nonrigid_registration_time)
        self._log("Nonrigid registration saved.")

    def preprocessing(self) -> None:
        self.run_prepreprocessing()
        self.save_preprocessing()

    def initial_registration(self) -> None:
        self.run_initial_registration()
        self.save_initial_registration()

    def nonrigid_registration(self) -> None:
        self.run_nonrigid_registration()
        self.save_nonrigid_registration()

    def _full_resolution_maps_from_current_field(self) -> Tuple[np.ndarray, np.ndarray]:
        field = self.current_displacement_field.detach().cpu().numpy()[0].astype(np.float32)
        field_h, field_w = field.shape[:2]
        grid_x = (2.0 * (np.arange(field_w, dtype=np.float32) + 0.5) / float(field_w)) - 1.0
        grid_y = (2.0 * (np.arange(field_h, dtype=np.float32) + 0.5) / float(field_h)) - 1.0
        identity_x, identity_y = np.meshgrid(grid_x, grid_y)
        sampling_x = identity_x + field[:, :, 0]
        sampling_y = identity_y + field[:, :, 1]

        target_width, target_height = self.target_original.size
        sampling_x = cv2.resize(sampling_x, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
        sampling_y = cv2.resize(sampling_y, (target_width, target_height), interpolation=cv2.INTER_LINEAR)

        source_work_width, source_work_height = self.source.size
        source_original_width, source_original_height = self.source_original.size
        map_x_work = ((sampling_x + 1.0) * float(source_work_width) - 1.0) / 2.0
        map_y_work = ((sampling_y + 1.0) * float(source_work_height) - 1.0) / 2.0
        map_x = map_x_work * (float(source_original_width) / float(source_work_width))
        map_y = map_y_work * (float(source_original_height) / float(source_work_height))
        return map_x.astype(np.float32), map_y.astype(np.float32)

    def _full_resolution_dense_displacement(self) -> np.ndarray:
        map_x, map_y = self._full_resolution_maps_from_current_field()
        target_width, target_height = self.target_original.size
        xs, ys = np.meshgrid(np.arange(target_width, dtype=np.float32), np.arange(target_height, dtype=np.float32))
        return np.stack([map_x - xs, map_y - ys], axis=-1).astype(np.float32)

    def _registered_image(self, transform: np.ndarray) -> Image.Image:
        if getattr(self, "current_transform_type", None) == "nonrigid" and hasattr(self, "current_displacement_field"):
            map_x, map_y = self._full_resolution_maps_from_current_field()
            source_array = np.asarray(self.source_original.convert("L"))
            warped = cv2.remap(
                source_array,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            return Image.fromarray(warped)

        if isinstance(transform, torch.Tensor):
            transform = getattr(self, "current_affine_transform", np.eye(3, dtype=np.float64)[:2, :])
        return self.source_original.transform(
            self.target_original.size,
            Image.AFFINE,
            tuple(transform.reshape(-1)),
            resample=Image.BILINEAR,
            fillcolor=0,
        )

    def _stage_summary(self, transform: np.ndarray, registration_time: float) -> dict:
        transform_for_summary = transform
        if getattr(self, "current_transform_type", None) == "nonrigid" and hasattr(self, "initial_transform"):
            transform_for_summary = self.initial_transform
        field_size = None
        if hasattr(self, "current_displacement_field") and self.current_displacement_field is not None:
            field_size = list(self.current_displacement_field.shape[1:3])
        return {
            "source": str(self.source_path),
            "target": str(self.target_path),
            "num_matches": int(getattr(self, "num_matches", 0)),
            "registration_time": float(registration_time),
            "transform_type": getattr(self, "current_transform_type", "affine"),
            "initial_transform": _transform_to_list(transform_for_summary),
            "affine_fullres_output_to_input": getattr(self, "current_affine_transform", np.eye(3, dtype=np.float64)[:2, :]).tolist(),
            "displacement_field_size": field_size,
            "source_original_size": list(self.source_original.size),
            "target_original_size": list(self.target_original.size),
            "source_registration_size": list(getattr(self, "source_registration_size", self.source.size)),
            "target_registration_size": list(getattr(self, "target_registration_size", self.target.size)),
            "preprocessing": getattr(self, "preprocessing_params", {}),
            "postprocessing": getattr(self, "padding_params", {}),
            "nonrigid_registration": getattr(self, "nonrigid_registration_stats", {}),
        }

    def _save_stage_results(self, save_dir: Path, transform: np.ndarray, registration_time: float) -> dict:
        save_dir.mkdir(parents=True, exist_ok=True)
        extension = _normalize_extension(self.registration_parameters.get("saving_params", {}).get("extension"), ".jpg")
        warped_source = self._registered_image(transform)
        source_path = save_dir / f"source{extension}"
        target_path = save_dir / f"target{extension}"
        warped_path = save_dir / f"warped_source{extension}"
        transform_path = save_dir / "affine_transform.npz"
        summary_path = save_dir / "postprocessing_params.json"

        if isinstance(transform, torch.Tensor) and hasattr(self, "current_displacement_field"):
            _, zeroreg_warping = _load_zeroreg_initial_registration_modules()
            warped_tensor = zeroreg_warping.warp_tensor(self.pre_source_tensor, self.current_displacement_field)
            _tensor_to_image(self.pre_source_tensor).save(source_path)
            _tensor_to_image(self.pre_target_tensor).save(target_path)
            _tensor_to_image(warped_tensor).save(warped_path)
        else:
            self.source.resize(self.target.size, Image.BILINEAR).save(source_path)
            self.target.save(target_path)
            warped_source.save(warped_path)
        affine_transform = getattr(self, "current_affine_transform", None)
        if affine_transform is None:
            if isinstance(transform, torch.Tensor):
                affine_transform = transform.detach().cpu().numpy()
            else:
                affine_transform = np.asarray(transform)

        np.savez(
            transform_path,
            initial_transform=np.asarray(
                _transform_to_list(getattr(self, "initial_transform", transform))
                if getattr(self, "current_transform_type", None) == "nonrigid"
                else _transform_to_list(transform),
                dtype=np.float64,
            ),
            affine_fullres_output_to_input=affine_transform,
            displacement_field=(
                self.current_displacement_field.detach().cpu().numpy()
                if getattr(self, "current_transform_type", None) == "nonrigid" and hasattr(self, "current_displacement_field")
                else np.array([], dtype=np.float32)
            ),
            num_matches=np.array([getattr(self, "num_matches", 0)], dtype=np.int32),
            source_size=np.array(self.source_original.size, dtype=np.int32),
            target_size=np.array(self.target_original.size, dtype=np.int32),
        )
        summary = self._stage_summary(transform, registration_time)
        summary.update(
            {
                "source_image": str(source_path),
                "target_image": str(target_path),
                "warped_source": str(warped_path),
                "transform_file": str(transform_path),
            }
        )
        _write_json(summary_path, summary)
        return summary

    def save_final(self) -> None:
        final_dir = self.save_path / self.case_name / "Results_Final"
        final_dir.mkdir(parents=True, exist_ok=True)
        final_extension = _normalize_extension(
            self.registration_parameters.get("saving_params", {}).get("final_extension"),
            ".tiff",
        )

        self.final_warped_path = final_dir / f"warped_source{final_extension}"
        self.final_transform_path = final_dir / "affine_transform.npz"
        self.final_npz_field_path = final_dir / "displacement_field.npz"
        self.final_mha_field_path = final_dir / "displacement_field.mha"
        self.final_postprocessing_path = final_dir / "postprocessing_params.json"
        self.overlay_before_path = final_dir / "overlay_before.png"
        self.overlay_after_path = final_dir / "overlay_after.png"

        if self.registration_parameters.get("save_final_images", True):
            registered = self._registered_image(self.current_transform)
            registered.save(self.final_warped_path)
            make_overlay(self.source_original, self.target_original).save(self.overlay_before_path)
            make_overlay(registered, self.target_original).save(self.overlay_after_path)

        affine_transform = getattr(self, "current_affine_transform", self.current_transform)
        np.savez(
            self.final_transform_path,
            initial_transform=np.asarray(
                _transform_to_list(getattr(self, "initial_transform", self.current_transform))
                if getattr(self, "current_transform_type", None) == "nonrigid"
                else _transform_to_list(self.current_transform),
                dtype=np.float64,
            ),
            affine_fullres_output_to_input=affine_transform,
            displacement_field=(
                self.current_displacement_field.detach().cpu().numpy()
                if getattr(self, "current_transform_type", None) == "nonrigid" and hasattr(self, "current_displacement_field")
                else np.array([], dtype=np.float32)
            ),
            num_matches=np.array([getattr(self, "num_matches", 0)], dtype=np.int32),
            source_size=np.array(self.source_original.size, dtype=np.int32),
            target_size=np.array(self.target_original.size, dtype=np.int32),
        )

        if self.registration_parameters.get("save_final_displacement_field", False):
            if getattr(self, "current_transform_type", None) == "nonrigid" and hasattr(self, "current_displacement_field"):
                dense_field = self._full_resolution_dense_displacement()
                np.savez(
                    self.final_npz_field_path,
                    initial_transform=np.asarray(_transform_to_list(getattr(self, "initial_transform", self.current_transform)), dtype=np.float64),
                    affine_fullres_output_to_input=affine_transform,
                    dense_displacement_field=dense_field,
                    source_size=np.array(self.source_original.size, dtype=np.int32),
                    target_size=np.array(self.target_original.size, dtype=np.int32),
                )
                _save_dense_displacement_field(dense_field, self.target_original.size, self.final_mha_field_path)
            else:
                np.savez(
                    self.final_npz_field_path,
                    initial_transform=np.asarray(_transform_to_list(self.current_transform), dtype=np.float64),
                    affine_fullres_output_to_input=affine_transform,
                    source_size=np.array(self.source_original.size, dtype=np.int32),
                    target_size=np.array(self.target_original.size, dtype=np.int32),
                )
                _save_affine_displacement_field(affine_transform, self.target_original.size, self.final_mha_field_path)

        summary = self._stage_summary(self.current_transform, self.total_registration_time)
        summary.update(
            {
                "warped_source": str(self.final_warped_path),
                "affine_transform": str(self.final_transform_path),
                "displacement_field_npz": str(self.final_npz_field_path),
                "displacement_field_mha": str(self.final_mha_field_path),
                "overlay_before": str(self.overlay_before_path),
                "overlay_after": str(self.overlay_after_path),
            }
        )
        _write_json(self.final_postprocessing_path, summary)
        self._log("Final results saved.")

    def run_registration(self, source_path: str, target_path: str, save_path: str) -> None:
        self.source_path = Path(source_path)
        self.target_path = Path(target_path)
        self.save_path = Path(save_path)
        start_time = time.time()
        self.load_images()
        self.preprocessing()
        self.initial_registration()
        self.nonrigid_registration()
        self.total_registration_time = time.time() - start_time
        self._log(f"Total registration time: {self.total_registration_time} seconds.")
        self.save_final()


def run_pair(
    source_path: Path,
    target_path: Path,
    output_prefix: Path,
    registration_parameters: dict,
    device_override: Optional[str] = None,
    overlay_width: int = 1024,
) -> dict:
    initial_params, preprocessing = split_parameters(registration_parameters)
    source_image = Image.open(source_path).convert("L")
    target_image = Image.open(target_path).convert("L")
    source_size = source_image.size
    target_size = target_image.size

    identity_initial = initial_params.get("initial_registration_function") == "identity_initial_alignment"
    zeroreg_params = build_zeroreg_params(initial_params, device_override)

    if identity_initial:
        transform = np.eye(3, dtype=np.float64)[:2, :]
        num_matches = 0
        source_registration_size = None
        target_registration_size = None
    else:
        registration_size = int(zeroreg_params["registration_size"])
        source_small, source_registration_size = resize_for_registration(source_image, registration_size)
        target_small, target_registration_size = resize_for_registration(target_image, registration_size)
        source_array = preprocess_array(source_small, preprocessing)
        target_array = preprocess_array(target_small, preprocessing)
        transform_small, num_matches, _, _ = perform_registration(source_array, target_array, zeroreg_params)
        transform = scaled_transform_to_full_resolution(
            transform_small,
            source_size,
            target_size,
            source_registration_size,
            target_registration_size,
        )

    registered = source_image.transform(
        target_image.size,
        Image.AFFINE,
        tuple(transform.reshape(-1)),
        resample=Image.BILINEAR,
        fillcolor=0,
    )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    registered_path = output_prefix.with_name(output_prefix.name + "_registered.tif")
    source_copy_path = output_prefix.with_name(output_prefix.name + "_source.tif")
    target_copy_path = output_prefix.with_name(output_prefix.name + "_target.tif")
    overlay_before_path = output_prefix.with_name(output_prefix.name + "_overlay_before.png")
    overlay_after_path = output_prefix.with_name(output_prefix.name + "_overlay_after.png")
    transform_path = output_prefix.with_name(output_prefix.name + "_transform.npz")
    summary_path = output_prefix.with_name(output_prefix.name + "_summary.json")

    registered.save(registered_path)
    source_image.save(source_copy_path)
    target_image.save(target_copy_path)
    make_overlay(source_image, target_image, overlay_width).save(overlay_before_path)
    make_overlay(registered, target_image, overlay_width).save(overlay_after_path)

    np.savez(
        transform_path,
        affine_fullres_output_to_input=transform,
        num_matches=np.array([num_matches], dtype=np.int32),
        source_size=np.array(source_size, dtype=np.int32),
        target_size=np.array(target_size, dtype=np.int32),
        source_registration_size=np.array(source_registration_size or [0, 0], dtype=np.int32),
        target_registration_size=np.array(target_registration_size or [0, 0], dtype=np.int32),
    )

    summary = {
        "source": str(source_path),
        "target": str(target_path),
        "registered_image": str(registered_path),
        "source_copy": str(source_copy_path),
        "target_copy": str(target_copy_path),
        "overlay_before": str(overlay_before_path),
        "overlay_after": str(overlay_after_path),
        "transform_file": str(transform_path),
        "summary_file": str(summary_path),
        "num_matches": int(num_matches),
        "affine_fullres_output_to_input": transform.tolist(),
        "source_size": list(source_size),
        "target_size": list(target_size),
        "source_registration_size": list(source_registration_size) if source_registration_size else None,
        "target_registration_size": list(target_registration_size) if target_registration_size else None,
        "identity_initial": identity_initial,
        "zeroreg_params": zeroreg_params,
        "preprocessing": preprocessing,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_registration(**config) -> dict:
    if "registration_parameters" in config:
        registration_parameters = dict(config["registration_parameters"])
    else:
        registration_parameters = load_parameters(config["registration_parameters_path"])

    source_path = Path(config["source_path"])
    target_path = Path(config["target_path"])
    output_path = Path(config["output_path"])
    experiment_name = config.get("case_name", "WSI_Registration")
    save_path = config.get("temporary_path")
    if save_path is None:
        save_path = ZEROREG_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = Path(save_path)
    output_path.mkdir(parents=True, exist_ok=True)
    save_path.mkdir(parents=True, exist_ok=True)

    registration_parameters["logging_path"] = save_path / "logs.txt"
    registration_parameters["case_name"] = experiment_name
    pipeline = ZeroReg_FullResolution(registration_parameters)
    pipeline.run_registration(str(source_path), str(target_path), str(save_path))

    final_dir = save_path / experiment_name / "Results_Final"
    summary = {
        "temporary_path": str(save_path),
        "final_dir": str(final_dir),
        "output_path": str(output_path),
    }

    warped_files = sorted(final_dir.glob("warped_source*"))
    if registration_parameters.get("save_final_images", True) and warped_files:
        warped_name = warped_files[0].name
        shutil.copy(warped_files[0], output_path / warped_name)
        summary["warped_source"] = str(output_path / warped_name)
        logs_path = save_path / "logs.txt"
        if logs_path.exists():
            shutil.copy(logs_path, output_path / "logs.txt")
            summary["logs"] = str(output_path / "logs.txt")
        if config.get("copy_target", False):
            target_name = "target" + target_path.suffix
            shutil.copy(target_path, output_path / target_name)
            summary["target"] = str(output_path / target_name)

    if config.get("save_displacement_field", False):
        mha_path = final_dir / "displacement_field.mha"
        npz_path = final_dir / "displacement_field.npz"
        if mha_path.exists():
            shutil.copy(mha_path, output_path / "displacement_field.mha")
            summary["displacement_field"] = str(output_path / "displacement_field.mha")
        if npz_path.exists():
            shutil.copy(npz_path, output_path / "displacement_field.npz")
            summary["displacement_field_npz"] = str(output_path / "displacement_field.npz")

    for filename in ["postprocessing_params.json", "affine_transform.npz", "overlay_before.png", "overlay_after.png"]:
        source_file = final_dir / filename
        if source_file.exists():
            shutil.copy(source_file, output_path / filename)
            summary[Path(filename).stem] = str(output_path / filename)

    if config.get("delete_temporary_results", False):
        shutil.rmtree(save_path)

    return summary

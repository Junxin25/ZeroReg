from typing import Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms


def resample(tensor: torch.Tensor, resample_ratio: float, mode: str = "bilinear") -> torch.Tensor:
    return F.interpolate(
        tensor,
        scale_factor=1 / resample_ratio,
        mode=mode,
        recompute_scale_factor=False,
        align_corners=False,
    )


def resample_tensor_to_size(tensor: torch.Tensor, new_size: Tuple[int, int], mode: str = "bilinear") -> torch.Tensor:
    return F.interpolate(tensor, size=new_size, mode=mode, align_corners=False)


def gaussian_smoothing(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel_size = int(sigma * 2.54)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel_size = max(kernel_size, 3)
    with torch.no_grad():
        return transforms.GaussianBlur(kernel_size, sigma)(tensor)


def calculate_resampling_ratio(
    source_size: Tuple[int, int],
    target_size: Tuple[int, int],
    resolution: int,
) -> float:
    max_size = max(source_size + target_size)
    if resolution <= 0:
        raise ValueError("registration_size must be positive.")
    return max(max_size / resolution, 1.0)


def initial_resampling(
    source: torch.Tensor,
    target: torch.Tensor,
    resolution: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    source_h, source_w = source.size(2), source.size(3)
    target_h, target_w = target.size(2), target.size(3)
    ratio = calculate_resampling_ratio((source_w, target_w), (source_h, target_h), resolution)
    sigma = min(max(ratio - 1, 0.1), 10)
    return resample(gaussian_smoothing(source, sigma), ratio), resample(gaussian_smoothing(target, sigma), ratio)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    if tensor.size(0) == 1:
        return tensor[0].permute(1, 2, 0).detach().cpu().numpy()
    return tensor.permute(0, 2, 3, 1).detach().cpu().numpy()


def image_to_tensor(image: np.ndarray, device: Union[str, torch.device]) -> torch.Tensor:
    return torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().to(device)


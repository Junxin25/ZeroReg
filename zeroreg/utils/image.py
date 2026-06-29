from typing import Tuple

import numpy as np
import torch

from . import tensor_ops


def prepare_registration_pair(
    source: torch.Tensor,
    target: torch.Tensor,
    registration_size,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    fixed_size = None
    resolution = registration_size
    if isinstance(registration_size, (list, tuple)):
        if len(registration_size) != 2:
            raise ValueError("registration_size list/tuple must have two values: [height, width].")
        fixed_size = (int(registration_size[0]), int(registration_size[1]))
        resolution = min(fixed_size)

    resampled_source, resampled_target = tensor_ops.initial_resampling(source, target, resolution)
    if fixed_size is not None:
        resampled_source = tensor_ops.resample_tensor_to_size(resampled_source, fixed_size)
        resampled_target = tensor_ops.resample_tensor_to_size(resampled_target, fixed_size)

    source_image = tensor_ops.tensor_to_image(resampled_source)[:, :, 0].astype(np.float32)
    target_image = tensor_ops.tensor_to_image(resampled_target)[:, :, 0].astype(np.float32)
    return resampled_source, resampled_target, source_image, target_image

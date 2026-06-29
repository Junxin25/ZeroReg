from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


def _resize_tensor(tensor: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    if tuple(tensor.shape[-2:]) == tuple(size):
        return tensor
    return F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)


def _resize_field(field: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    if tuple(field.shape[1:3]) == tuple(size):
        return field
    return F.interpolate(
        field.permute(0, 3, 1, 2),
        size=size,
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)


def _identity_grid(size: Tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    height, width = size
    theta = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0)
    return F.affine_grid(theta, (1, 1, height, width), align_corners=False)


def _warp_tensor(tensor: torch.Tensor, displacement_field: torch.Tensor) -> torch.Tensor:
    grid = _identity_grid(
        tuple(displacement_field.shape[1:3]),
        displacement_field.device,
        displacement_field.dtype,
    )
    return F.grid_sample(
        tensor,
        grid + displacement_field,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )


def _global_ncc_loss(source: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    source_centered = source - source.mean(dim=(-2, -1), keepdim=True)
    target_centered = target - target.mean(dim=(-2, -1), keepdim=True)
    numerator = (source_centered * target_centered).mean(dim=(-2, -1))
    denominator = torch.sqrt(
        source_centered.square().mean(dim=(-2, -1)) * target_centered.square().mean(dim=(-2, -1)) + eps
    )
    return -(numerator / denominator.clamp_min(eps)).mean()


def _local_ncc_loss(source: torch.Tensor, target: torch.Tensor, win_size: int = 7, eps: float = 1e-6) -> torch.Tensor:
    win_size = max(3, int(win_size))
    if win_size % 2 == 0:
        win_size += 1
    padding = win_size // 2
    filt = torch.ones((1, 1, win_size, win_size), dtype=source.dtype, device=source.device)
    window_area = float(win_size * win_size)

    source_sum = F.conv2d(source, filt, padding=padding)
    target_sum = F.conv2d(target, filt, padding=padding)
    source_sq_sum = F.conv2d(source * source, filt, padding=padding)
    target_sq_sum = F.conv2d(target * target, filt, padding=padding)
    cross_sum = F.conv2d(source * target, filt, padding=padding)

    source_mean = source_sum / window_area
    target_mean = target_sum / window_area
    cross = cross_sum - target_mean * source_sum - source_mean * target_sum + source_mean * target_mean * window_area
    source_var = source_sq_sum - 2 * source_mean * source_sum + source_mean * source_mean * window_area
    target_var = target_sq_sum - 2 * target_mean * target_sum + target_mean * target_mean * window_area

    ncc = cross.square() / (source_var * target_var + eps)
    return -ncc.mean()


def _similarity_loss(source: torch.Tensor, target: torch.Tensor, params: dict) -> torch.Tensor:
    cost_function = params.get("cost_function", "ncc_local")
    if cost_function == "mse":
        return F.mse_loss(source, target)
    if cost_function == "ncc_global":
        return _global_ncc_loss(source, target)
    if cost_function == "ncc_local":
        win_size = params.get("cost_function_params", {}).get("win_size", 7)
        return _local_ncc_loss(source, target, win_size=win_size)
    raise ValueError(f"Unsupported nonrigid cost_function: {cost_function}")


def _diffusion_loss(field: torch.Tensor) -> torch.Tensor:
    dx = field[:, :, 1:, :] - field[:, :, :-1, :]
    dy = field[:, 1:, :, :] - field[:, :-1, :, :]
    return dx.square().mean() + dy.square().mean()


def _as_schedule(values, used_levels: int, default) -> List:
    if isinstance(values, list) and values:
        if len(values) >= used_levels:
            return values[-used_levels:]
        return [values[0]] * (used_levels - len(values)) + values
    return [default for _ in range(used_levels)]


def _level_sizes(base_size: Tuple[int, int], used_levels: int) -> List[Tuple[int, int]]:
    height, width = base_size
    sizes = []
    for level in range(used_levels):
        scale = 1.0 / float(2 ** (used_levels - level - 1))
        level_h = max(16, int(round(height * scale)))
        level_w = max(16, int(round(width * scale)))
        sizes.append((min(height, level_h), min(width, level_w)))
    unique_sizes = []
    for size in sizes:
        if not unique_sizes or unique_sizes[-1] != size:
            unique_sizes.append(size)
    return unique_sizes


def _registration_size(base_size: Tuple[int, int], max_size) -> Tuple[int, int]:
    if not max_size:
        return base_size
    max_size = int(max_size)
    if max_size <= 0:
        return base_size
    height, width = base_size
    current_max = max(height, width)
    if current_max <= max_size:
        return base_size
    scale = float(max_size) / float(current_max)
    return max(16, int(round(height * scale))), max(16, int(round(width * scale)))


def instance_optimization_nonrigid_registration(
    source: torch.Tensor,
    target: torch.Tensor,
    initial_displacement_field: torch.Tensor,
    params: dict,
) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    """Optimize a dense displacement field after initial affine/rigid alignment."""
    device = torch.device(params.get("device", source.device))
    source = source.detach().to(device)
    target = target.detach().to(device)
    initial_field = initial_displacement_field.detach().to(device)

    base_size = tuple(initial_field.shape[1:3])
    optimization_size = _registration_size(base_size, params.get("registration_size"))
    source = _resize_tensor(source, optimization_size)
    target = _resize_tensor(target, optimization_size)
    initial_field = _resize_field(initial_field, optimization_size)

    used_levels = int(params.get("used_levels", params.get("num_levels", 3)))
    used_levels = max(1, used_levels)
    sizes = _level_sizes(optimization_size, used_levels)
    used_levels = len(sizes)
    iterations = _as_schedule(params.get("iterations"), used_levels, 100)
    learning_rates = _as_schedule(params.get("learning_rates"), used_levels, 0.0025)
    alphas = _as_schedule(params.get("alphas"), used_levels, 1.0)

    total_field = None
    level_summaries = []
    for level_index, size in enumerate(sizes):
        level_source = _resize_tensor(source, size)
        level_target = _resize_tensor(target, size)
        if total_field is None:
            level_field = _resize_field(initial_field, size)
        else:
            level_field = _resize_field(total_field.detach(), size)
        reference_field = _resize_field(initial_field, size)

        field_delta = torch.nn.Parameter(level_field - reference_field)
        optimizer = torch.optim.Adam([field_delta], lr=float(learning_rates[level_index]))
        n_iter = int(iterations[level_index])
        alpha = float(alphas[level_index])
        last_similarity = None
        last_regularization = None

        for _ in range(max(0, n_iter)):
            optimizer.zero_grad(set_to_none=True)
            total_level_field = reference_field + field_delta
            warped = _warp_tensor(level_source, total_level_field)
            similarity = _similarity_loss(warped, level_target, params)
            regularization = _diffusion_loss(field_delta)
            loss = similarity + alpha * regularization
            loss.backward()
            optimizer.step()
            last_similarity = float(similarity.detach().cpu())
            last_regularization = float(regularization.detach().cpu())

        total_field = (reference_field + field_delta).detach()
        level_summaries.append(
            {
                "level": level_index + 1,
                "size": list(size),
                "iterations": n_iter,
                "learning_rate": float(learning_rates[level_index]),
                "alpha": alpha,
                "similarity_loss": last_similarity,
                "regularization_loss": last_regularization,
            }
        )

    final_field = _resize_field(total_field, base_size).detach()
    final_warped = _warp_tensor(source, final_field).detach()
    stats = {
        "nonrigid_registration_function": "instance_optimization_nonrigid_registration",
        "cost_function": params.get("cost_function", "ncc_local"),
        "regularization_function": params.get("regularization_function", "diffusion_relative"),
        "optimization_size": list(optimization_size),
        "output_field_size": list(base_size),
        "levels": level_summaries,
    }
    return final_field, final_warped, stats

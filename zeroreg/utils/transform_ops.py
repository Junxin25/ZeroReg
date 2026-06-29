import numpy as np
import torch


def points_to_homogeneous(points: np.ndarray) -> np.ndarray:
    return np.concatenate((points, np.ones((points.shape[0], 1), dtype=points.dtype)), axis=1)


def calculate_affine_transform(source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    transform, _, _, _ = np.linalg.lstsq(source_points, target_points, rcond=None)
    return transform.T


def calculate_rigid_transform(source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    target = target_points.ravel()
    source_h = points_to_homogeneous(source_points)
    source = np.zeros((2 * source_points.shape[0], 2 * source_points.shape[1]), dtype=source_points.dtype)
    source[0::2, 0 : target_points.shape[1] + 1] = source_h
    source[1::2, 0 : target_points.shape[1] + 1] = source_h
    source[1::2, 1] = -source.copy()[1::2, 0]
    source[1::2, 0] = source.copy()[1::2, 1]
    source[1::2, 2] = 0
    source[1::2, 3] = 1
    params = np.linalg.pinv(source) @ target
    return np.array(
        [
            [params[0], params[1], params[2]],
            [-params[1], params[0], params[3]],
            [0, 0, 1],
        ],
        dtype=source_points.dtype,
    )


def affine_to_theta(transform: np.ndarray, shape: tuple) -> torch.Tensor:
    height, width = shape[0], shape[1]
    theta = torch.zeros([2, 3])
    theta[0, 0] = transform[0, 0]
    theta[0, 1] = transform[0, 1] * height / width
    theta[0, 2] = transform[0, 2] * 2 / width + theta[0, 0] + theta[0, 1] - 1
    theta[1, 0] = transform[1, 0] * width / height
    theta[1, 1] = transform[1, 1]
    theta[1, 2] = transform[1, 2] * 2 / height + theta[1, 0] + theta[1, 1] - 1
    return theta


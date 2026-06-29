from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ..utils import transform_ops


@dataclass
class ZeroGeometryResult:
    transform: np.ndarray
    num_matches: int
    source_matches: np.ndarray
    target_matches: np.ndarray


class ZeroAlignmentHead(nn.Module):
    """Estimate a geometric transform from ZeroReg graph correspondences."""

    def __init__(self, params: dict):
        super().__init__()
        self.transform_type = params.get("transform_type", "affine")
        self.min_matches = int(params.get("min_matches", 3))

    def forward(
        self,
        source_keypoints: torch.Tensor,
        target_keypoints: torch.Tensor,
        matches0: torch.Tensor,
    ) -> ZeroGeometryResult:
        kpts0 = source_keypoints[0].detach().cpu().numpy()
        kpts1 = target_keypoints[0].detach().cpu().numpy()
        matches = matches0[0].detach().cpu().numpy()

        valid = matches > -1
        matched_source = kpts0[valid]
        matched_target = kpts1[matches[valid]]
        num_matches = int(len(matched_source))

        if num_matches < self._required_matches():
            return ZeroGeometryResult(np.eye(3), num_matches, matched_source, matched_target)

        if self.transform_type == "affine":
            transform = transform_ops.calculate_affine_transform(
                transform_ops.points_to_homogeneous(matched_target),
                transform_ops.points_to_homogeneous(matched_source),
            )
        elif self.transform_type == "rigid":
            transform = transform_ops.calculate_rigid_transform(matched_target, matched_source)
        else:
            raise ValueError("ZeroReg supports transform_type='affine' or 'rigid'.")

        return ZeroGeometryResult(transform, num_matches, matched_source, matched_target)

    def _required_matches(self) -> int:
        if self.transform_type == "rigid":
            return max(2, self.min_matches)
        return max(3, self.min_matches)


def affine_to_theta(transform: np.ndarray, image_shape: tuple, template: torch.Tensor) -> torch.Tensor:
    theta = transform_ops.affine_to_theta(transform.astype(np.float64), image_shape)
    return theta.type_as(template).unsqueeze(0)

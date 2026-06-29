from typing import Tuple, Union

import numpy as np
import torch
from torch import nn

from .config import default_zeroreg_params
from .modules import ZeroAlignmentHead, ZeroFeatureEncoder, ZeroGeometryResult, ZeroGraphMatcher
from .modules.geometry import affine_to_theta
from .utils import prepare_registration_pair


class ZeroReg(nn.Module):
    """
    ZeroReg registration architecture.

    The model follows a detect-encode, graph-match, and geometry-estimate
    sequence while exposing a compact initial-alignment interface.
    """

    def __init__(self, params: dict = None):
        super().__init__()
        self.params = {**default_zeroreg_params(), **(params or {})}
        self.device_name = self.params.get("device", "cuda:0")
        self.feature_encoder = ZeroFeatureEncoder(self.params)
        self.graph_matcher = ZeroGraphMatcher(self.params)
        self.alignment_head = ZeroAlignmentHead(self.params)
        self.to(self.device_name)
        self.eval()

    @torch.no_grad()
    def forward(self, source_image: np.ndarray, target_image: np.ndarray) -> ZeroGeometryResult:
        source_tensor = self._image_to_tensor(source_image)
        target_tensor = self._image_to_tensor(target_image)

        source_features = self.feature_encoder(source_tensor)
        target_features = self.feature_encoder(target_tensor)
        matches = self.graph_matcher(source_features, target_features)

        return self.alignment_head(
            source_features.keypoints,
            target_features.keypoints,
            matches["matches0"],
        )

    def _image_to_tensor(self, image: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float().to(self.device_name)


def perform_registration(
    source: np.ndarray,
    target: np.ndarray,
    params: dict,
) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    model = ZeroReg(params)
    result = model(source, target)
    return result.transform, result.num_matches, result.target_matches, result.source_matches


def zeroreg_initial_alignment(
    source: torch.Tensor,
    target: torch.Tensor,
    params: dict,
) -> Union[torch.Tensor, Tuple[torch.Tensor, int]]:
    params = {**default_zeroreg_params(), **(params or {})}
    echo = params.get("echo", False)
    return_num_matches = params.get("return_num_matches", False)

    resampled_source, resampled_target, source_image, target_image = prepare_registration_pair(
        source,
        target,
        params.get("registration_size", 620),
    )

    if echo:
        print(f"[ZeroReg] Resampled source size: {resampled_source.size()}")
        print(f"[ZeroReg] Resampled target size: {resampled_target.size()}")

    transform, num_matches, _, _ = perform_registration(source_image, target_image, params)
    theta = affine_to_theta(
        transform,
        (resampled_source.size(2), resampled_source.size(3)),
        source,
    )

    if echo:
        print(f"[ZeroReg] Final transform: {theta}")
        print(f"[ZeroReg] Number of matches: {num_matches}")

    if return_num_matches:
        return theta, num_matches
    return theta


def zeroreg(
    source: torch.Tensor,
    target: torch.Tensor,
    params: dict,
) -> Union[torch.Tensor, Tuple[torch.Tensor, int]]:
    return zeroreg_initial_alignment(source, target, params)

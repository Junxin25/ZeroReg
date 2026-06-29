from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

from ..paths import resolve_project_path
from .zero_graph import ZeroPointDetector


@dataclass
class ZeroFeatureSet:
    keypoints: torch.Tensor
    scores: torch.Tensor
    descriptors: torch.Tensor
    image: torch.Tensor


class ZeroFeatureEncoder(nn.Module):
    """
    ZeroReg local feature encoder.

    The default implementation uses a SuperPoint-compatible detector and
    descriptor head, wrapped behind ZeroReg naming and data structures.
    """

    def __init__(self, params: dict):
        super().__init__()
        self.params = params
        self.device_name = params.get("device", "cuda:0")
        self.detector = ZeroPointDetector(
            {
                "descriptor_dim": params.get("descriptor_dim", 256),
                "nms_radius": params.get("nms_radius", 4),
                "keypoint_threshold": params.get("keypoint_threshold", 0.005),
                "max_keypoints": params.get("max_keypoints", 3000),
            }
        )
        self._load_weights(params.get("superpoint_weights_path"))
        self.detector.eval()

    def _load_weights(self, weights_path: Optional[str]) -> None:
        if not weights_path:
            return
        weights = resolve_project_path(weights_path)
        if not weights.exists():
            raise FileNotFoundError(f"ZeroReg feature weights not found: {weights}")
        state = torch.load(str(weights), map_location=self.device_name)
        self.detector.load_state_dict(state)

    def forward(self, image: torch.Tensor) -> ZeroFeatureSet:
        prediction = self.detector({"image": image})
        keypoints = torch.stack(prediction["keypoints"])
        scores = torch.stack(prediction["scores"])
        descriptors = torch.stack(prediction["descriptors"])
        return ZeroFeatureSet(
            keypoints=keypoints,
            scores=scores,
            descriptors=descriptors,
            image=image,
        )

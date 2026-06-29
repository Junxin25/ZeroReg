from typing import Optional

import torch
from torch import nn

from ..paths import resolve_project_path
from .features import ZeroFeatureSet
from .zero_graph import ZeroGraphTransportMatcher


class ZeroGraphMatcher(nn.Module):
    """
    ZeroReg graph matcher.

    It performs descriptor, score, and keypoint-position fusion followed by
    self/cross graph propagation and optimal-transport matching.
    """

    def __init__(self, params: dict):
        super().__init__()
        self.params = params
        self.device_name = params.get("device", "cuda:0")
        self.matcher = ZeroGraphTransportMatcher(
            {
                "descriptor_dim": params.get("descriptor_dim", 256),
                "sinkhorn_iterations": params.get("sinkhorn_iterations", 30),
                "match_threshold": params.get("match_threshold", 0.3),
            }
        )
        self._load_weights(params.get("superglue_weights_path"))
        self.matcher.eval()

    def _load_weights(self, weights_path: Optional[str]) -> None:
        if not weights_path:
            return
        weights = resolve_project_path(weights_path)
        if not weights.exists():
            raise FileNotFoundError(f"ZeroReg graph weights not found: {weights}")
        state = torch.load(str(weights), map_location=self.device_name)
        self.matcher.load_state_dict(state)

    def forward(self, source: ZeroFeatureSet, target: ZeroFeatureSet) -> dict:
        data = {
            "keypoints0": source.keypoints,
            "keypoints1": target.keypoints,
            "scores0": source.scores,
            "scores1": target.scores,
            "descriptors0": source.descriptors,
            "descriptors1": target.descriptors,
            "image0": source.image,
            "image1": target.image,
        }
        return self.matcher(data)

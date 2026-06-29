from copy import deepcopy
from typing import List, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def zero_nms(scores: torch.Tensor, nms_radius: int) -> torch.Tensor:
    if nms_radius < 0:
        raise ValueError("nms_radius must be non-negative.")

    def max_pool(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius)

    zeros = torch.zeros_like(scores)
    keep = scores == max_pool(scores)
    for _ in range(2):
        occupied = max_pool(keep.float()) > 0
        suppressed = torch.where(occupied, zeros, scores)
        new_keep = suppressed == max_pool(suppressed)
        keep = keep | (new_keep & (~occupied))
    return torch.where(keep, scores, zeros)


def remove_border_points(
    keypoints: torch.Tensor,
    scores: torch.Tensor,
    border: int,
    height: int,
    width: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    valid_h = (keypoints[:, 0] >= border) & (keypoints[:, 0] < height - border)
    valid_w = (keypoints[:, 1] >= border) & (keypoints[:, 1] < width - border)
    valid = valid_h & valid_w
    return keypoints[valid], scores[valid]


def top_keypoints(
    keypoints: torch.Tensor,
    scores: torch.Tensor,
    limit: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if limit < 0 or limit >= len(keypoints):
        return keypoints, scores
    scores, indices = torch.topk(scores, limit, dim=0)
    return keypoints[indices], scores


def sample_zero_descriptors(keypoints: torch.Tensor, descriptors: torch.Tensor, cell: int = 8) -> torch.Tensor:
    batch, channels, height, width = descriptors.shape
    keypoints = keypoints - cell / 2 + 0.5
    scale = keypoints.new_tensor([width * cell - cell / 2 - 0.5, height * cell - cell / 2 - 0.5])
    keypoints = keypoints / scale[None]
    keypoints = keypoints * 2 - 1
    sampled = F.grid_sample(
        descriptors,
        keypoints.view(batch, 1, -1, 2),
        mode="bilinear",
        align_corners=True,
    )
    return F.normalize(sampled.reshape(batch, channels, -1), p=2, dim=1)


class ZeroPointDetector(nn.Module):
    default_config = {
        "descriptor_dim": 256,
        "nms_radius": 4,
        "keypoint_threshold": 0.005,
        "max_keypoints": -1,
        "remove_borders": 4,
    }

    def __init__(self, config: dict):
        super().__init__()
        self.config = {**self.default_config, **config}
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256

        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)
        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)
        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(c5, self.config["descriptor_dim"], kernel_size=1, stride=1, padding=0)

        max_keypoints = self.config["max_keypoints"]
        if max_keypoints == 0 or max_keypoints < -1:
            raise ValueError("max_keypoints must be positive or -1.")

    def forward(self, data: dict) -> dict:
        image = data["image"]
        x = self.relu(self.conv1a(image))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))

        scores = self.convPb(self.relu(self.convPa(x)))
        scores = F.softmax(scores, dim=1)[:, :-1]
        batch, _, coarse_h, coarse_w = scores.shape
        scores = scores.permute(0, 2, 3, 1).reshape(batch, coarse_h, coarse_w, 8, 8)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(batch, coarse_h * 8, coarse_w * 8)
        scores = zero_nms(scores, self.config["nms_radius"])

        keypoints = [torch.nonzero(score_map > self.config["keypoint_threshold"]) for score_map in scores]
        point_scores = [score_map[tuple(points.t())] for score_map, points in zip(scores, keypoints)]
        keypoints, point_scores = list(
            zip(
                *[
                    remove_border_points(points, pts_scores, self.config["remove_borders"], coarse_h * 8, coarse_w * 8)
                    for points, pts_scores in zip(keypoints, point_scores)
                ]
            )
        )

        if self.config["max_keypoints"] >= 0:
            keypoints, point_scores = list(
                zip(
                    *[
                        top_keypoints(points, pts_scores, self.config["max_keypoints"])
                        for points, pts_scores in zip(keypoints, point_scores)
                    ]
                )
            )

        keypoints = [torch.flip(points, [1]).float() for points in keypoints]
        descriptors = self.convDb(self.relu(self.convDa(x)))
        descriptors = F.normalize(descriptors, p=2, dim=1)
        descriptors = [sample_zero_descriptors(points[None], desc[None], 8)[0] for points, desc in zip(keypoints, descriptors)]

        return {
            "keypoints": keypoints,
            "scores": point_scores,
            "descriptors": descriptors,
        }


def build_mlp(channels: List[int], use_batch_norm: bool = True) -> nn.Sequential:
    layers = []
    for idx in range(1, len(channels)):
        layers.append(nn.Conv1d(channels[idx - 1], channels[idx], kernel_size=1, bias=True))
        if idx < len(channels) - 1:
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(channels[idx]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def normalize_zero_keypoints(keypoints: torch.Tensor, image_shape: torch.Size) -> torch.Tensor:
    _, _, height, width = image_shape
    one = keypoints.new_tensor(1)
    size = torch.stack([one * width, one * height])[None]
    center = size / 2
    scaling = size.max(1, keepdim=True).values * 0.7
    return (keypoints - center[:, None, :]) / scaling[:, None, :]


class ZeroKeypointEncoder(nn.Module):
    def __init__(self, feature_dim: int, layers: List[int]):
        super().__init__()
        self.encoder = build_mlp([3] + layers + [feature_dim])
        nn.init.constant_(self.encoder[-1].bias, 0.0)

    def forward(self, keypoints: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([keypoints.transpose(1, 2), scores.unsqueeze(1)], dim=1)
        return self.encoder(inputs)


def zero_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dim = query.shape[1]
    scores = torch.einsum("bdhn,bdhm->bhnm", query, key) / dim**0.5
    prob = F.softmax(scores, dim=-1)
    return torch.einsum("bhnm,bdhm->bdhn", prob, value), prob


class ZeroMultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, model_dim: int):
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads.")
        self.dim = model_dim // num_heads
        self.num_heads = num_heads
        self.merge = nn.Conv1d(model_dim, model_dim, kernel_size=1)
        self.proj = nn.ModuleList([deepcopy(self.merge) for _ in range(3)])

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        batch = query.size(0)
        query, key, value = [
            layer(x).view(batch, self.dim, self.num_heads, -1)
            for layer, x in zip(self.proj, (query, key, value))
        ]
        output, _ = zero_attention(query, key, value)
        return self.merge(output.contiguous().view(batch, self.dim * self.num_heads, -1))


class ZeroAttentionalPropagation(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int):
        super().__init__()
        self.attn = ZeroMultiHeadAttention(num_heads, feature_dim)
        self.mlp = build_mlp([feature_dim * 2, feature_dim * 2, feature_dim])
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        message = self.attn(target, source, source)
        return self.mlp(torch.cat([target, message], dim=1))


class ZeroAttentionalGraph(nn.Module):
    def __init__(self, feature_dim: int, layer_names: List[str]):
        super().__init__()
        self.layers = nn.ModuleList([ZeroAttentionalPropagation(feature_dim, 4) for _ in layer_names])
        self.names = layer_names

    def forward(self, desc0: torch.Tensor, desc1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer, name in zip(self.layers, self.names):
            if name == "cross":
                src0, src1 = desc1, desc0
            else:
                src0, src1 = desc0, desc1
            desc0 = desc0 + layer(desc0, src0)
            desc1 = desc1 + layer(desc1, src1)
        return desc0, desc1


def log_sinkhorn(scores: torch.Tensor, log_mu: torch.Tensor, log_nu: torch.Tensor, iterations: int) -> torch.Tensor:
    u = torch.zeros_like(log_mu)
    v = torch.zeros_like(log_nu)
    for _ in range(iterations):
        u = log_mu - torch.logsumexp(scores + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(scores + u.unsqueeze(2), dim=1)
    return scores + u.unsqueeze(2) + v.unsqueeze(1)


def log_transport(scores: torch.Tensor, alpha: torch.Tensor, iterations: int) -> torch.Tensor:
    batch, source_count, target_count = scores.shape
    one = scores.new_tensor(1)
    src = source_count * one
    trg = target_count * one

    bins0 = alpha.expand(batch, source_count, 1)
    bins1 = alpha.expand(batch, 1, target_count)
    alpha = alpha.expand(batch, 1, 1)

    couplings = torch.cat(
        [
            torch.cat([scores, bins0], dim=-1),
            torch.cat([bins1, alpha], dim=-1),
        ],
        dim=1,
    )

    norm = -(src + trg).log()
    log_mu = torch.cat([norm.expand(source_count), trg.log()[None] + norm])
    log_nu = torch.cat([norm.expand(target_count), src.log()[None] + norm])
    log_mu = log_mu[None].expand(batch, -1)
    log_nu = log_nu[None].expand(batch, -1)
    return log_sinkhorn(couplings, log_mu, log_nu, iterations) - norm


def arange_like(x: torch.Tensor, dim: int) -> torch.Tensor:
    return x.new_ones(x.shape[dim]).cumsum(0) - 1


class ZeroGraphTransportMatcher(nn.Module):
    default_config = {
        "descriptor_dim": 256,
        "keypoint_encoder": [32, 64, 128, 256],
        "GNN_layers": ["self", "cross"] * 9,
        "sinkhorn_iterations": 100,
        "match_threshold": 0.2,
    }

    def __init__(self, config: dict):
        super().__init__()
        self.config = {**self.default_config, **config}
        descriptor_dim = self.config["descriptor_dim"]
        self.kenc = ZeroKeypointEncoder(descriptor_dim, self.config["keypoint_encoder"])
        self.gnn = ZeroAttentionalGraph(descriptor_dim, self.config["GNN_layers"])
        self.final_proj = nn.Conv1d(descriptor_dim, descriptor_dim, kernel_size=1, bias=True)
        self.bin_score = nn.Parameter(torch.tensor(1.0))

    def forward(self, data: dict) -> dict:
        desc0, desc1 = data["descriptors0"], data["descriptors1"]
        kpts0, kpts1 = data["keypoints0"], data["keypoints1"]

        if kpts0.shape[1] == 0 or kpts1.shape[1] == 0:
            shape0, shape1 = kpts0.shape[:-1], kpts1.shape[:-1]
            return {
                "matches0": kpts0.new_full(shape0, -1, dtype=torch.int),
                "matches1": kpts1.new_full(shape1, -1, dtype=torch.int),
                "matching_scores0": kpts0.new_zeros(shape0),
                "matching_scores1": kpts1.new_zeros(shape1),
            }

        kpts0_norm = normalize_zero_keypoints(kpts0, data["image0"].shape)
        kpts1_norm = normalize_zero_keypoints(kpts1, data["image1"].shape)
        desc0 = desc0 + self.kenc(kpts0_norm, data["scores0"])
        desc1 = desc1 + self.kenc(kpts1_norm, data["scores1"])
        desc0, desc1 = self.gnn(desc0, desc1)
        desc0 = self.final_proj(desc0)
        desc1 = self.final_proj(desc1)

        scores = torch.einsum("bdn,bdm->bnm", desc0, desc1)
        scores = scores / self.config["descriptor_dim"]**0.5
        scores = log_transport(scores, self.bin_score, self.config["sinkhorn_iterations"])

        max0 = scores[:, :-1, :-1].max(2)
        max1 = scores[:, :-1, :-1].max(1)
        indices0, indices1 = max0.indices, max1.indices
        mutual0 = arange_like(indices0, 1)[None] == indices1.gather(1, indices0)
        mutual1 = arange_like(indices1, 1)[None] == indices0.gather(1, indices1)
        zero = scores.new_tensor(0)
        mscores0 = torch.where(mutual0, max0.values.exp(), zero)
        mscores1 = torch.where(mutual1, mscores0.gather(1, indices1), zero)
        valid0 = mutual0 & (mscores0 > self.config["match_threshold"])
        valid1 = mutual1 & valid0.gather(1, indices1)
        indices0 = torch.where(valid0, indices0, indices0.new_tensor(-1))
        indices1 = torch.where(valid1, indices1, indices1.new_tensor(-1))

        return {
            "matches0": indices0,
            "matches1": indices1,
            "matching_scores0": mscores0,
            "matching_scores1": mscores1,
        }

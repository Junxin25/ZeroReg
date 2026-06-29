from .paths import SUPERGLUE_WEIGHTS, SUPERPOINT_WEIGHTS


def default_zeroreg_params() -> dict:
    """Default parameters for ZeroReg initial alignment."""
    return {
        "device": "cuda:0",
        "echo": False,
        "show": False,
        "registration_size": 620,
        "return_num_matches": False,
        "transform_type": "affine",
        "superpoint_weights_path": str(SUPERPOINT_WEIGHTS),
        "superglue_weights_path": str(SUPERGLUE_WEIGHTS),
        "descriptor_dim": 256,
        "nms_radius": 4,
        "keypoint_threshold": 0.005,
        "max_keypoints": 3000,
        "sinkhorn_iterations": 30,
        "match_threshold": 0.3,
        "min_matches": 3,
    }


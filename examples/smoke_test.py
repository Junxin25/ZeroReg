import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zeroreg import zeroreg_initial_alignment


def main() -> None:
    source = torch.zeros(1, 1, 128, 128)
    target = torch.zeros(1, 1, 128, 128)
    source[:, :, 32:96, 32:96] = 1.0
    target[:, :, 36:100, 40:104] = 1.0

    theta, num_matches = zeroreg_initial_alignment(
        source,
        target,
        {
            "device": "cpu",
            "registration_size": 128,
            "return_num_matches": True,
            "max_keypoints": 256,
            "echo": True,
        },
    )
    print("theta_shape:", tuple(theta.shape))
    print("num_matches:", int(num_matches))
    print("theta:", theta)


if __name__ == "__main__":
    main()


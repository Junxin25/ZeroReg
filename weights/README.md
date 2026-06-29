# Model Weights

Place pretrained checkpoints here for a self-contained ZeroReg clone:

```text
weights/
  superpoint_v1.pth
  superglue_outdoor.pth
```

Alternatively, set explicit environment variables:

```bash
export ZEROREG_SUPERPOINT_WEIGHTS=/path/to/superpoint_v1.pth
export ZEROREG_SUPERGLUE_WEIGHTS=/path/to/superglue_outdoor.pth
```

Large checkpoint files are intentionally ignored by git.


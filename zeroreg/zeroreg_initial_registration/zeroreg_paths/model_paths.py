import pathlib


### Ready Models Paths ###
models_path = pathlib.Path(__file__).resolve().parents[3] / "weights"
superpoint_model_path = models_path / 'superpoint_v1.pth'
superglue_model_path = models_path / "superglue_outdoor.pth"

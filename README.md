# ZeroReg

ZeroReg is a pairwise image registration framework for histology and microscopy images.

## Installation

Clone the repository and enter the project folder:

```bash
git clone https://github.com/Junxin25/ZeroReg.git
cd ZeroReg
```

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate zeroreg
```

If the environment already exists:

```bash
conda env update -f environment.yml --prune
conda activate zeroreg
```

Alternatively, install with pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `pyvips` reports a missing system library on Ubuntu/WSL, install `libvips`:

```bash
sudo apt-get update
sudo apt-get install -y libvips
```

Check GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Checkpoints

Place the pretrained checkpoints in:

```text
weights/superpoint_v1.pth
weights/superglue_outdoor.pth
```

You can also set custom checkpoint paths:

```bash
export ZEROREG_SUPERPOINT_WEIGHTS=/path/to/superpoint_v1.pth
export ZEROREG_SUPERGLUE_WEIGHTS=/path/to/superglue_outdoor.pth
```

## Run the Demo

The example script registers:

```text
data/mice04_cd31_647_20X_S1_C4_CV_00000-1.tif
data/mice04_invitro_20X_S1_C4_CV_00000.tif
```

Run:

```bash
bash zeroreg_examples/run_registration.sh
```

The results are saved to:

```text
data/output/example_registration/
```

Main outputs:

```text
warped_source.tiff
overlay_before.png
overlay_after.png
affine_transform.npz
displacement_field.mha
displacement_field.npz
postprocessing_params.json
logs.txt
```

## Enable Nonrigid Registration

By default, `zeroreg_params/default_zeroreg.json` runs initial/rigid registration only:

```json
"run_nonrigid_registration": false
```

To run nonrigid registration after the initial/rigid step, change it to:

```json
"run_nonrigid_registration": true
```

The nonrigid settings are controlled in the same file:

```json
"nonrigid_registration_params": {
  "nonrigid_registration_function": "instance_optimization_nonrigid_registration",
  "registration_size": 4096,
  "num_levels": 3,
  "used_levels": 3,
  "iterations": [40, 60, 80],
  "learning_rates": [0.01, 0.005, 0.0025],
  "alphas": [0.2, 0.5, 1.0]
}
```

When nonrigid registration is enabled, `warped_source.tiff` is generated from the optimized dense displacement field. The dense field is saved in:

```text
displacement_field.npz
displacement_field.mha
```

## Run Your Own Images

Use:

```bash
python zeroreg/run.py \
  --srcp /path/to/source.tif \
  --trgp /path/to/target.tif \
  --out data/output/my_case \
  --params zeroreg_params/default_zeroreg.json \
  --exp MyCase \
  --temp data/output/my_case/temp \
  --sdf \
  --cpt
```

`source.tif` is the moving image. `target.tif` is the fixed image. The registered source image will be saved in the output folder.

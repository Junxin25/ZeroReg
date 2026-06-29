#!/bin/bash
: '
This example shows how to use ZeroReg from the command line (single registration).
'
# Assumes that the correct venv with all the libraries installed is activated.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PATH_TO_SCRIPT="${PROJECT_ROOT}/zeroreg/run.py"
SOURCE_PATH="${PROJECT_ROOT}/data/mice04_cd31_647_20X_S1_C4_CV_00000-1.tif"
TARGET_PATH="${PROJECT_ROOT}/data/mice04_invitro_20X_S1_C4_CV_00000.tif"
PARAMS="${PROJECT_ROOT}/zeroreg_params/default_zeroreg.json"
SAVE_PATH="${PROJECT_ROOT}/data/output/example_registration"
CASE_NAME=Example
TEMP_DIR="$SAVE_PATH/temp"
# --sdf - Save affine transform parameters for downstream transfer.
# --cpt - Copy the target to the output folder.
# --dtmp - Delete temporary results.

python "$PATH_TO_SCRIPT" --srcp "$SOURCE_PATH" --trgp "$TARGET_PATH" --out "$SAVE_PATH" --params "$PARAMS" --exp "$CASE_NAME" --temp "$TEMP_DIR" --sdf --cpt

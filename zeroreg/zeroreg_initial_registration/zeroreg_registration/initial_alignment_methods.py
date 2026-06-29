import os
import sys
from typing import Callable

import torch as tc

current_file = sys.modules[__name__]
sys.path.append(os.path.join(os.path.dirname(__file__), "."))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from zeroreg_initial_alignment import multi_feature as mf
from zeroreg_utils import utils as u


def identity_initial_alignment(source: tc.Tensor, target: tc.Tensor, params: dict) -> tc.Tensor:
    return u.create_identity_transform(source)


def multi_feature(source: tc.Tensor, target: tc.Tensor, params: dict) -> tc.Tensor:
    return mf.multi_feature(source, target, params)


def get_function(function_name: str) -> Callable:
    return getattr(current_file, function_name)

"""Pym reference: slow, plain numpy oracle of the DeepSeek V4.1 Flash forward pass. """
from .config import ModelConfig
from .model import Model, Numerics, FP32, OFFICIAL, Dumper, Session, clone_global_only
from .weights import WeightStore, toy_weights, tensor_specs
__all__ = ["ModelConfig", "Model", "Numerics", "FP32", "OFFICIAL", "Dumper", "Session", "clone_global_only", "WeightStore", "toy_weights", "tensor_specs"]

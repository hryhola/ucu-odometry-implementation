"""Global settings shared by every module."""

import random
from importlib.util import find_spec

import numpy as np

DEFAULT_SEED = 42


def get_device(name: str = "auto"):
    """torch device: "auto" takes cuda, then mps, then cpu."""
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def make_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """The only place that creates RNGs; also seeds the global state of random, numpy, cv2 and torch."""
    random.seed(seed)
    np.random.seed(seed)
    if find_spec("cv2"):
        import cv2

        cv2.setRNGSeed(seed)
    if find_spec("torch"):
        import torch

        torch.manual_seed(seed)
    return np.random.default_rng(seed)

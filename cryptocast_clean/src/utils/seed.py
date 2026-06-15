"""
src/utils/seed.py
Set all random seeds for fully reproducible experiments.
"""

import os
import random
import numpy as np


def set_seed(seed: int = 42) -> None:
    """
    Fix random seeds across Python, NumPy, and TensorFlow.

    Call this once at the start of any training script or notebook.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

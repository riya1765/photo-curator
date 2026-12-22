"""Two small helpers for vectors, kept apart so the server does not need PyTorch."""
import numpy as np


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def mean_vector(vecs):
    v = vecs.mean(axis=0)
    return v / np.linalg.norm(v)

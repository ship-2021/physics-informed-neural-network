import numpy as np

def analytical_solution(x, t, alpha=0.01):
    return np.sin(np.pi * x) * np.exp(-(np.pi ** 2) * alpha * t)
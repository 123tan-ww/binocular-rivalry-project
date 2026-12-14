"""为两个神经元群体生成独立的、有时间相关性的输入波动。"""

from math import exp

import numpy as np
from scipy.signal import lfilter


def ou_noise(seed, sigma, step, count, *, tau):
    """返回 (count, 2) 的 OU 噪声。sigma 是稳态标准差，tau 与步长使用同一时间单位。"""
    rng = np.random.default_rng(seed)
    rho = exp(-step / tau)
    gaussian = rng.standard_normal((count, 2))
    # 第一个样本来自稳态分布。此后每步保留上一步的 rho 倍，再补入独立随机量。
    gaussian[0] *= sigma
    gaussian[1:] *= sigma * np.sqrt(-np.expm1(-2 * step / tau))
    return lfilter([1.], [1., -rho], gaussian, axis=0)

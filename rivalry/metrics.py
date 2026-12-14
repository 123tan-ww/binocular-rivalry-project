"""兼容原有指标接口，具体计算见 dominance 和 dynamics。"""

from .dominance import Switches, detect_switches, summarize_dominance
from .dynamics import ClassificationOptions, classify_dynamics

__all__ = [
    "Switches", "detect_switches", "summarize_dominance",
    "ClassificationOptions", "classify_dynamics",
]

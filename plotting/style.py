"""全项目图中蓝色、橙色依次对应群体 A/B 或神经适应/突触抑郁。"""

import matplotlib


BLUE = "#155985"
ORANGE = "#aa4624"
DARK = "#28343c"
MODEL_NAMES = {"Adaptation-LC": "神经适应模型", "Depression-LC": "突触抑郁模型"}


def configure():
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                            "Noto Sans SC", "Source Han Sans SC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

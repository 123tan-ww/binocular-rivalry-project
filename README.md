# 双眼竞争中的感知切换

南京大学《神经科学导论》课程项目

左眼持续看竖条纹，右眼持续看横条纹，为什么看到的图像会交替变化？我们用两组相互抑制的神经元模拟这种竞争，比较神经适应和突触抑郁两种机制，再用已发表的人体实验检验预测。

当人只看见图像 A 时，实验者暂时撤去另一幅图像 B，再重新呈现 B。**撤去 B 越久，恢复后 A 还能独占视野的时间就越短。** 两个模型都能预测这一趋势，但在长时间撤去 B 后，都低估了 A 剩余的独占时长。我们分别检验了输入的恢复速度、模型怎样判断独占结束，以及改变基线周期会不会影响这个结论。[期末研究报告](docs/期末研究报告.md)

## 第一次打开项目

| 你想做什么 | 建议从哪里开始 |
| --- | --- |
| 看懂两组神经元如何轮流占优 | [项目介绍](docs/项目介绍.md)里有一轮交替的活动与适应曲线 |
| 看某个实验怎样做、哪一行代码可以改 | 从下面的实验表进入对应章节，每章末尾都有“复核与修改” |
| 核对报告中的数字 | [查数示例](docs/代码使用与复现指南.md#从报告中的一个数字查回原始结果) · [结果索引](results/README.md) |
| 查方程、参数来源或原论文图号 | [模型原理与数学公式](docs/模型原理与数学公式.md) · [文献综述](docs/文献综述.md) |

## 按研究问题找实验

| 研究问题 | 实验和结果 | 程序 |
| --- | --- | --- |
| 输入增强时，模型何时交替、何时停在一侧？ | [M1 经典模型复现](docs/实验设计与结果/M1_经典竞争模型复现.md) | [复现周期曲线](experiments/m1_model_reproduction.py) |
| 切换前哪一侧先明显变化？ | [M2 切换机制](docs/实验设计与结果/M2_感知切换的动力学机制.md) | [轨迹、消融与状态图](experiments/m2_switching_mechanisms.py) |
| 每次主导的时间为什么长短不一？ | [M3 噪声与适应](docs/实验设计与结果/M3_随机噪声与主导时长.md) | [加噪与统计](experiments/m3_noise_and_adaptation.py) |
| 切换速度相同的两个模型怎样响应输入失衡？ | [M4 模型比较](docs/实验设计与结果/M4_两种竞争模型的比较.md) | [匹配周期和偏置对照](experiments/m4_model_comparison.py) |
| 双侧刺激一起增强时，切换会变快吗？ | [M5 Levelt 第四命题](docs/实验设计与结果/M5_刺激强度与Levelt法则.md) | [计算切换率](experiments/m5_levelt_laws.py) |
| 模型能否解释人的主导时长？ | [拓展 人体实验对照](docs/实验设计与结果/拓展_模型与人体实验的比较.md) | [单侧减弱](experiments/unilateral_contrast.py) · [撤去](experiments/stimulus_withdrawal.py) · [恢复速度](experiments/input_recovery.py) · [独占判据](experiments/dominance_criterion.py) |

## 运行 M1

已有图表和数据可直接阅读。准备改代码时，在含有 `requirements.txt` 的仓库根目录创建环境，先试跑五个代表输入。项目复现使用 Python 3.13.9，[运行记录](results/m1_model_reproduction/run_metadata.json)列出了依赖版本。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m experiments.m1_model_reproduction --stage smoke --out results/review/m1_smoke
```

**macOS 或 Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m experiments.m1_model_reproduction --stage smoke --out results/review/m1_smoke
```

打开 `results/review/m1_smoke/smoke_checks.json`，确认 `pass` 为 `true`。再看同一目录下的 `figures/five_trajectories.png`，与[参考图](results/m1_model_reproduction/figures/five_trajectories.png)对照。其余实验的命令、输入文件和修改示例见[代码使用与复现指南](docs/代码使用与复现指南.md)。

## 一起修改

从小组当前使用的分支建立自己的工作分支，试算文件写到 `results/review/`。提交合并请求时，写明改了什么、复核了哪个条件。如果改动影响报告中的结论，一起更新对应的图表和文字。

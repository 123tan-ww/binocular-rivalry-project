# 双眼竞争中感知切换的计算机制研究

南京大学《神经科学导论》课程项目

左眼持续看竖条纹，右眼持续看横条纹，为什么看到的图像会交替变化？我们用两组相互抑制的神经元模拟这种竞争，比较神经适应和突触抑郁两种机制，再用已发表的人体实验检验预测。

**研究与汇报**　[期末研究报告](docs/期末研究报告.md) · [课堂汇报 PPT](docs/课堂汇报/课堂汇报.pptx) · [完整 PDF](docs/课堂汇报/课堂汇报.pdf)

**排练与答辩**　[8 分钟限时稿](docs/课堂汇报/8分钟限时稿.md) · [完整逐页讲稿](docs/课堂汇报/逐页讲稿.md) · [4 分钟答辩问答](docs/课堂汇报/答辩问答.md) · [完整版打印手卡](docs/课堂汇报/讲稿与答辩手卡.pdf)

PPT 前 14 页讲研究内容，第 15 页致谢并展示 GitHub 仓库二维码，第 16–25 页是隐藏的答辩备用页。第 2 页可以直接看图讲解，也可以配合[30 秒三维演示](docs/课堂演示.md#8-分钟课堂汇报)。

**[3D 神经实验室](demo/three/index.html)**　双击 `demo/three/index.html`，选择“60 秒演示”观看带中文字幕的自动讲解。也可自由旋转视角、调节参数或观察三维相空间。

**[打开双眼竞争实验室](demo/index.html)**　下载完整仓库后，双击 `demo/index.html` 即可离线调参、播放和导出轨迹。课堂演示顺序见[演示指南](docs/课堂演示.md)。

![两组神经元的活动与神经适应随时间变化](results/m1_model_reproduction/figures/主导活动与神经适应.png)

上图中，蓝线高于橙线时 A 主导，反过来时 B 主导。下图显示，在 A 持续活跃的这段时间里，A 的适应逐渐积累，削弱了自身的反应。两侧的外部刺激一直保持不变。

当人只看见图像 A 时，实验者暂时撤去另一幅图像 B，再重新呈现 B。**撤去 B 越久，恢复后 A 还能独占视野的时间就越短。** 两个模型都能预测这一趋势，但在长时间撤去 B 后，都低估了 A 剩余的独占时长。加入噪声后，模型预测的剩余比例更接近人体结果。以突触抑郁模型为例，按各自基线撤去 66% 后，模型预测 A 还能主导约 0.38 秒，人体实验图上约为 0.99 秒。

## 第一次打开项目

| 你想做什么 | 建议从哪里开始 |
| --- | --- |
| 看懂两组神经元如何轮流占优 | [项目介绍](docs/项目介绍.md)里有一轮交替的活动与适应曲线 |
| 了解代码怎样生成图表 | [项目框架](#项目框架)用 M1 的五组轨迹图说明各目录怎样配合 |
| 查看某个实验的做法、修改参数 | 从[实验表](#按研究问题找实验)进入对应章节，每章末尾都有“复核与修改” |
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
| 一段主导得久，下一段也倾向于更久吗？ | [M6 主导时长的序列相关性](docs/实验设计与结果/M6_主导时长的序列相关性.md) | [滞后相关、置换检验和时间常数对照](experiments/m6_serial_correlation.py) |
| 为什么相邻主导时长会正相关？ | [M6 原理与代码详解](docs/M6_原理与代码详解.md) | [切换时的适应状态回放](experiments/m6_switch_replay.py) |
| 交接时，适应差值和总量哪一项更重要？ | [M6.1 适应差值与总量的分离干预](docs/实验设计与结果/M6.1_适应差值与总量的分离干预.md) | [四组回放和等幅扰动](experiments/m6_1_adaptation_components.py) |
| 知道交接状态后，上一段时长还能提高预测准确度吗？ | [M6.2 交接状态与下一段时长预测](docs/实验设计与结果/M6.2_交接状态与下一段时长预测.md) | [按种子划分训练与测试](experiments/m6_2_switch_prediction.py) |
| 反转适应差值的偏差，能让正相关转负吗？ | [M6.3 适应差值的剂量响应与反向干预](docs/实验设计与结果/M6.3_适应差值的剂量响应与反向干预.md) | [五档缩放与配对回放](experiments/m6_3_adaptation_scaling.py) |
| 每次交接都干预，负相关还能保持吗？ | [M6.4 持续干预下的主导时长序列](docs/实验设计与结果/M6.4_持续干预下的主导时长序列.md) | [闭环干预、逐段时长与五档对照](experiments/m6_4_closed_loop.py) |
| 运行 20 分钟后，关联还在吗？ | [M6.5 长时稳定性与滞后相关](docs/实验设计与结果/M6.5_长时稳定性与滞后相关.md) | [四个时间窗和滞后 1～5 段对照](experiments/m6_5_persistence.py) |
| 参考差值偏高或偏低会改变结论吗？ | [M6.6 参考差值的标定敏感性](docs/实验设计与结果/M6.6_参考差值的标定敏感性.md) | [中心偏移与边界检查](experiments/m6_6_center_sensitivity.py) |
| 噪声能否缩小长撤去后的预测偏差？ | [M7 含噪声的刺激撤去实验](docs/实验设计与结果/M7_含噪声的刺激撤去实验.md) | [基线标定、独立验证、等时对照和变异系数](experiments/m7_noisy_withdrawal.py) |
| 两种慢反馈同时存在，预测会改善吗？ | [M8 神经适应与突触抑郁共存](docs/实验设计与结果/M8_神经适应与突触抑郁共存.md) | [四组比较和留出检验](experiments/m8_mixed_feedback.py) |
| 模型能否解释人的主导时长？ | [拓展 人体实验对照](docs/实验设计与结果/拓展_模型与人体实验的比较.md) | [单侧减弱](experiments/unilateral_contrast.py) · [撤去](experiments/stimulus_withdrawal.py) · [恢复速度](experiments/input_recovery.py) · [独占判据](experiments/dominance_criterion.py) |

## 项目框架

改实验条件，先看 `experiments/` 里的对应脚本。改模型方程，找 `rivalry/models/`。如果只想调整图的文字、配色或布局，直接看 `plotting/`。

```text
仓库根目录
├── docs/             项目介绍、文献、公式、各项实验和期末报告
├── configs/          M1 的模型参数、初始状态、输入条件和求解设置
├── data/             从已发表的人体实验图中读取的坐标
├── experiments/      设定各组实验条件，调用模型，汇总结果
├── rivalry/          各实验共用的计算方法
│   ├── models/       神经适应模型和突触抑郁模型
│   ├── integration.py  计算神经活动随时间的变化
│   ├── noise.py        生成随时间波动的随机输入
│   ├── dominance.py    找到切换时刻，计算主导时长和周期
│   └── dynamics.py     判断持续交替、单侧占优等状态
├── plotting/         各实验的绘图程序和公共样式
├── tests/            复核代码、文档链接和实验数据的小测试
└── results/          按实验保存结果，每项下有 data/ 表格、figures/ 图片和 JSON 记录
```

**以 M1 的[五组轨迹图](results/m1_model_reproduction/figures/five_trajectories.png)为例，图中的曲线从哪里来？**

1. [M1 实验程序](experiments/m1_model_reproduction.py)从 [m1.json](configs/m1.json) 的 `examples` 读取五个输入强度，依次给 A、B 两侧施加等强刺激。
2. [仿真程序](experiments/simulation.py)调用[神经适应模型](rivalry/models/adaptation.py)，计算两侧的活动和适应程度，判断每组输入产生的状态。
3. M1 把每个采样时刻的数值存入[轨迹表](results/m1_model_reproduction/data/example_trajectories.csv)，把各条件的状态和周期存入[汇总表](results/m1_model_reproduction/data/examples.csv)。[绘图程序](plotting/m1.py)用这两张表画出曲线，并根据[切换时刻表](results/m1_model_reproduction/data/example_switches.csv)在交替的轨迹上标出竖虚线。

其他实验会用到哪些已有结果、改完后需要重跑哪些步骤，见[复现指南中的依赖表](docs/代码使用与复现指南.md#修改上游数据后怎样重算)。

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

后续问题、候选实验和展示方案见[可选扩展](docs/可选扩展.md)。

从最新的 `main` 建立自己的工作分支，试算文件写到 `results/review/`。提交合并请求时，写明改了什么、复核了哪个条件。如果改动影响报告中的结论，一起更新对应的图表和文字。

[自动检查](https://github.com/123tan-ww/binocular-rivalry-project/actions/workflows/checks.yml)会在推送代码或向 `main` 提交合并请求时运行。也可以在本地按[复现指南](docs/代码使用与复现指南.md#提交前快速检查)做同样的检查。

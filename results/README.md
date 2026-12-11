# 怎样查实验结果

想核对期末报告中的数字，可以直接在 GitHub 打开下面的 CSV。每行对应的条件见表头。PNG 用来读趋势，JSON 保存运行设置或验收记录。报告的每张图和生成它的数据均可在这些目录里找到。[期末研究报告](../docs/期末研究报告.md) · [复跑步骤](../docs/02_实验任务与步骤.md)

## 从报告的问题找到原始数据

| 想核对什么 | 看图 | 查数字与设置 |
| --- | --- | --- |
| [M1](../run_m1.py)　同样的持续输入何时引起交替？ | [五组轨迹](m1/five_trajectories.png) · [对照论文图 5B](m1/figure5b_reproduction.png) | [五个输入和初态对照](m1/examples.csv) · [820 个输入与互抑组合](m1/sweep.csv) · [与原图的逐点比较](m1/figure5b_comparison.csv) · [验收记录](m1/validation.json) |
| [M2](../experiments/m2.py)　切换前哪一侧先有明显变化？ | [换手前后的两侧活动](m2/switch_mechanisms.png) · [状态图](m2/state_map.png) | [换手前两侧的变化量](m2/pre_switch_changes.csv) · [关闭适应或互抑后的结果](m2/ablations.csv) · [状态图逐点数据](m2/state_grid.csv) |
| [M3](../experiments/m3.py)　随机输入怎样改变每次主导的时长？ | [时长分布](m3/dominance_distributions.png) | [按条件汇总](m3/summary_statistics.csv) · [每条轨迹](m3/per_seed.csv) · [随机种子和步长](m3/settings.json) |
| [M4](../experiments/m4.py)　原本换得一样快的两种模型怎样响应输入偏置？ | [更换基线周期后的比较](m4/relative_period_sensitivity.png) | [周期 300 的等比例偏置](m4/matched_period_relative_bias.csv) · [周期 250、350 的同类对照](m4/relative_period_sensitivity.csv) · [等强输入与论文图 4A 的对照](m4/figure4a_comparison.csv) |
| [M5](../experiments/m5.py)　双侧增强与单侧减弱时，人和模型有什么共同点？ | [两侧一起增强](m5/levelt_iv_switch_rates.png) · [只减弱一侧](psychophysics/unilateral_contrast.png) | [换手变快或变慢的输入区间](m5/trend_intervals.csv) · [单侧减弱的逐条件数据](psychophysics/unilateral_contrast.csv) |
| [撤去 B](../experiments/psychophysics.py) 后，A、B 的活动与内部状态怎样改变？ | [刺激何时恢复、恢复后还能主导多久](psychophysics/撤去时长与剩余主导.png) | [恢复时的活动、慢变量和剩余时长](psychophysics/stimulus_withdrawal.csv) · [人体参考值](psychophysics/human_reference.csv) |
| 长撤去的时长差距能否用[输入恢复速度](../experiments/restoration.py)或[独占判据](../experiments/exclusive_readout.py)解释？ | [减慢输入恢复](psychophysics/restoration_speed.png) · [改变独占判据](psychophysics/readout_comparison.png) | [从恢复开始、完成分别计时](psychophysics/restoration_speed.csv) · [三种计时与人体的误差](psychophysics/readout_comparison.csv) · [判据与数值精度](psychophysics/readout_settings.json) |

## 读表时先看单位和分母

- **时间。** M1、M2、M4 的轨迹使用模型时间单位。M3 的 `mean_seconds` 用秒。M5 的切换率是每模型时间单位的换手次数。只有稳定交替才有完整周期，周期列空白时先看同一行的 `state` 和 `reason`。
- **主导段。** 在 M3 汇总表中，`n` 是起止两次换手都落在观察窗内的段数，`no_switch_seeds` 是全程没有确认到换手的轨迹数。比较 `cv` 时取相同的换手判据（`detector`）。[判据和例子](../docs/06_后续实验结果.md)
- **撤去比例。** `withdrawal_fraction=0.66` 表示撤去的时长占基线单次主导时长的 66%。撤去过程中 B 的输入设为零。模型的剩余时长从恢复 B 开始算，旧判据算到两侧活动相交，新判据算到 A 失去两倍活动优势。
- **百分比与百分点。** 独占判据表中，`crossing_normalized`、`endpoint_only_normalized`、`exclusive_normalized` 分别对应原判据、只改终点、全程按独占计时。读数 0.13 表示基线的 13%。前两列沿用活动交叉基线，第三列除以按独占定义的基线。`exclusive_minus_human_pp` 已用百分点表示，负值表示模型预测 A 比人体组均值更早失去独占。
- **人体参考值。** `human_reference.csv` 来自已发表图上组均值的估读。`study=Kang2010_3`、`series=counterphase` 对应撤去实验图 3C 的反相闪烁条件。`Cao2021_3b` 来自另一项单侧对比度实验。原图坐标、线性换算和参照基线可以逐步复核。[图上坐标](../configs/psychophysics_reference.csv) · [换算代码](../experiments/psychophysics.py) · [原论文入口](../docs/01_文献研读.md)

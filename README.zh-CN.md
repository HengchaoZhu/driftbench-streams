![DriftBench Streams](docs/banner.svg)

# DriftBench Streams

[发布说明](CHANGELOG.md) · [实验设计](BENCHMARK.md) · [English](README.md)

当预测误差升高时，模型该立即重训、切换算法，还是再等几条标签？DriftBench 在可控的合成数据流上比较这些决策。相同场景和种子下，各方法面对相同的数据与标签延迟。

在 10 个随机种子上，无延迟突变场景的平均预测误差从冻结模型的 11.801 降至触发重训的 2.406。平稳场景中，冻结模型的误差最低。图中显示均值与标准差，不能据此推断其他数据集上的表现。

![Prequential MSE by method and label delay](docs/results.svg)

在 Python 3.11 或 3.12 虚拟环境中，进入项目根目录运行

```sh
python -m pip install -e .
python -m aas.experiments run --config configs/tiny.yaml --out results/tiny --no-plots --workers 2
```

查看 `results/tiny/report.md` 和 `results/tiny/results.csv`。预期有 20 条记录。这个例子只有一个种子，只能验证流程。A1 使用模拟控制器，不能据此评价真实大模型。

想观察延迟的影响，可以按[英文说明](README.md)中的第二条实验命令运行。完整网格规模较大，先阅读[实验设计](BENCHMARK.md)。默认无需 API 密钥，不含真实数据。运行输出可能包含配置和模型交互记录，请保留在本机。


## 历史校准与轻量组合

在[离线回放](docs/real-replay.md#calibrate-on-separate-history)中用 `--calibration-rows 500` 单独留出 500 条历史数据，估计特征和目标的尺度。两种反馈延迟共用相同的评分时间段。误差按原始单位计算，均方误差使用原始单位的平方。

`B4_light` 用 Hedge 组合 B1 滚动回归和 B2 在线递推。运行下面的合成实验，可将它和两个单模型、完整组合一起比较。

```sh
python -m aas.experiments run --config configs/light.yaml --out results/light --no-plots
```

## 简单均值基准

[`mean50`](docs/real-replay.md#rolling-mean-baseline) 只取最近 50 个已到达标签的算术平均值。标签不足 50 个时使用已有标签，首个标签到达前预测零。离线回放可用 `--methods mean50 B1_rolling B2_rls B4_light` 进行同一时间段的对照。用下面的命令在合成数据上比较稳定、突变和非线性场景。

```sh
python -m aas.experiments run --config configs/mean.yaml --out results/mean --no-plots
```

## 工作流程

![Runtime data flow](docs/architecture.svg)

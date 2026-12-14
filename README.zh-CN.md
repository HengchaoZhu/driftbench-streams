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


## 工作流程

![Runtime data flow](docs/architecture.svg)

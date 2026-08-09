# Task2 CM-Attention-WNet

任务二使用 RGB、FFA_A 和 FFA_AV 组成五通道输入，输出动脉、全血管和静脉三个通道。
`../FR-UNet-master` 保存参考 FR-UNet 实现和预训练权重，本目录保存改进模型。

训练：

```bash
bash run_train.sh
```

预测与后处理已拆分。先生成原始概率图，再生成最终 PNG：

```bash
bash run_predict.sh --val-root /path/to/validation --weights-dir ./out
bash run_postprocessing.sh --probability-dir ./probabilities --output-dir ./Task2
```

后处理默认使用全血管 0.5/0.2 和动静脉 0.6/0.15 双阈值，并执行骨架端点追踪。

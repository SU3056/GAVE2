# GAVE2 提交代码

本目录按挑战赛任务组织代码，原始参考算法和本项目改进入口分开保存。

## Task1

- `SeqNet-master/`：SeqNet 基础算法及其 `utils` 依赖。
- `task1/`：本项目实际使用的训练、预测和 A/V 图结构后处理入口。

从 `Task1/task1` 运行入口时，程序会自动将同级 `SeqNet-master` 加入模块搜索路径。

## Task2

- `FR-UNet-master/`：FR-UNet 基础实现和 DRIVE 等预训练权重。
- `task2/`：CM-Attention-WNet 的训练、模型、数据集和损失实现。
- `task2/predict.py`：生成细化网络的原始概率图，保存为压缩的 `.npz` 文件。
- `task2/postprocessing.py`：执行双阈值分割、骨架端点追踪和 PNG 输出。

建议依次运行 `run_train.sh`、`run_predict.sh` 和 `run_postprocessing.sh`。数据路径可以通过对应的命令行参数或环境变量覆盖。

## Task3

- `MNet_DeepCDR-master/`：任务三实际依赖的 M-Net、DiscSeg 模型定义、工具模块和两个预训练权重。
- `task3/`：视盘提取、任务二结果读取和血管参数计算流水线。



# Task1 改进代码

本目录包含任务一实际使用的 `train.py`、`predict.py` 和 `postprocess_av_graph.py`。
基础 SeqNet 网络及工具模块位于同级 `../SeqNet-master`，三个入口会自动将该目录加入模块搜索路径。

训练前需要按 SeqNet 数据格式准备数据，并在 `train.py` 中确认数据集名称和初始权重。预测示例：

```bash
python predict.py --input /path/to/images --output ./output --weights /path/to/model.hdf5
```

独立执行 A/V 图结构后处理：

```bash
python postprocess_av_graph.py --input ./output
```

# Task3 血管参数测量

本目录包含任务三改进流水线。基础 DiscSeg、M-Net 定义和预训练权重位于同级
`../MNet_DeepCDR-master`。

流水线读取原始 RGB 图像和任务二的三通道结果，生成视盘掩膜，并输出 CRAE、CRVE、AVR、
动静脉密度和动静脉分形维数。

```bash
bash run_task3.sh
```

也可以直接运行 `task3_pipeline.py` 并通过命令行参数指定输入、任务二结果和输出目录。

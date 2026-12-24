# MobileCLIP 动态图 / CINN 训练推理

该目录补充 PaddleClas MobileCLIP 迁移 PR #3451 的 GPU 对照入口，放在现有 TIPC 测试目录下。
PaddleX 通知提到的内部 `train_benchmark/` 未在公开 PaddleX 仓库找到；本目录提供同名风格的
`mobileclip_dynamic.sh` 和 `mobileclip_dynamicTostatic.sh`，不表示已集成到 PaddleX。

支持 `mobileclip_s0`、`mobileclip_s1`、`mobileclip_s2`、`mobileclip_b`、`mobileclip_blt`。
模型空间为 `yubb/MobileCLIP-Paddle`；先下载其中 `weights/` 和 `inputs/`。
运行依赖 PaddleClas 依赖及支持 CUDA/CINN 的 Paddle。本次环境 Paddle 3.4.0.dev20260324，FP32、单卡 RTX 3090。

```bash
export PYTHON_BIN=/path/to/python
export GPU_ID=0
export WEIGHTS_DIR=/path/to/downloaded/weights
export INPUTS_DIR=/path/to/downloaded/inputs
export VARIANT=mobileclip_s0
export RESULTS_DIR=/path/to/new-results
bash test_tipc/cinn/mobileclip/mobileclip_dynamic.sh
bash test_tipc/cinn/mobileclip/mobileclip_dynamicTostatic.sh
# 对照失败返回非零，原始材料仍完整保留。
"$PYTHON_BIN" test_tipc/cinn/mobileclip/run.py --repo . \
  --variant "$VARIANT" --weights-dir "$WEIGHTS_DIR" \
  --output "$RESULTS_DIR" --compare-only
```

也可设 `MODE=both` 运行 `run_common.sh` 一次完成两端与对照。支持 `STEPS`、`LEARNING_RATE`；默认20步、SGD 1e-5。
两个后端均从相同预训练图像权重、seed=23新建的1000类分类头开始，使用同一份落盘输入。
已存在的后端输出拒绝覆盖。训练使用两张 ImageNet 样本，label smoothing=0.1；推理使用完整预训练图文模型及保存的合成图像/token。
CINN 使用 `to_static(backend="CINN", full_graph=False)`，允许 graph break；profiler 分别验证训练与推理实际执行 CINN。
训练态 BatchNorm 单独保留原生前反向，避免当前 Paddle 的 primitive 分解改变运行方差估计；相邻子图继续使用 CINN。
B、B-LT 的训练态注意力、LayerNorm、GELU、Linear 也保留原生，避免小数值差异在预训练编码器中逐步放大；其余可编译子图继续使用 CINN。
S1 的训练态 fused convolution、卷积 FFN、空间注意力和投影组件也保留原生，残差子图可用 CINN；这项限制较大，不能据此声称其卷积或注意力已由 CINN 加速。
S1、B、B-LT 将 SOT 最小子图大小设为1，并以 profiler 检查实际执行，不能把全部回退的结果记为通过。
这些兼容限制仅用于训练；推理态仍可由 CINN 编译。不改变学习率、训练步数、BatchNorm 训练模式或数值阈值。
结果记录保留原生的具体层/组件名、实际分类 batch 大小和最小子图大小；当前不据此宣称整个模型均由 CINN 执行或获得加速。
BatchNorm 的运行均值、方差仍参与训练后状态采样对照；不计入可学习参数名单。

每端保存逐step `loss.jsonl`、`run.log`、`result.json`、分类初始/训练后logits、图文推理输出及采样梯度/参数。
CINN端还保存profiler trace。`comparison.json` 同时报告成功与失败项；严格阈值 rtol=0.002、atol=0.00002。

## 已有运行结论与范围

修复后五个变体的两模式各20步 loss、首步梯度采样、训练后参数/运行缓冲区采样、分类初始/训练后 logits 和原始图文推理对照通过；训练、推理均有真实 CINN 执行。
训练保留两张原始固定样本，未通过扩大 batch、冻结 BatchNorm、梯度裁剪或放宽阈值获得通过。失败试验和诊断材料仅保留本地排查，不上传模型空间。
五变体的原始预训练图文推理均通过。所有结论仅针对保存的两张样本或图文合成输入，不代表完整 ImageNet 精度或正式加速比。

BatchNorm、注意力和 MCi 组件回归使用小输入训练3步，对照完整梯度和状态，并要求实际 CINN 执行；同时检查 checkpoint 键名和参数对象身份未改变：

```bash
CUDA_VISIBLE_DEVICES=0 python test_tipc/cinn/mobileclip/test_batch_norm.py
CUDA_VISIBLE_DEVICES=0 python test_tipc/cinn/mobileclip/test_attention.py
CUDA_VISIBLE_DEVICES=0 python test_tipc/cinn/mobileclip/test_mci.py
```

## 模型空间材料

`scripts/readme.md` 保存本说明；根训练日志对应 S0，五个变体另有各自的训练日志子目录。
训练日志上传为 `scripts/train_log/dy.log.txt`、`cinn.log.txt` 及 `<变体>/dy.log.txt`、`cinn.log.txt`；
推理输入、输出、结果和 trace 保存在 `scripts/infer_log/<变体>/`。
五个变体均包含完整训练/推理的两端 `run.log.txt`，CINN 的两类任务分别附带 trace；`comparison.json` 明确记录各检查项和实际执行要求。
因AIStudio限制按用户确认追加 `.txt`，内容与原 `.log` 相同。预训练图像/图文权重保存在 `weights/<变体>/`。
使用完整模型，不使用缩层checkpoint；1000类分类头按固定seed随机初始化。
模型权重使用上游 `LICENSE_MODELS`，代码及第三方来源见 `docs/zh_CN/models/ImageNet1k/MobileCLIP/licenses/`。

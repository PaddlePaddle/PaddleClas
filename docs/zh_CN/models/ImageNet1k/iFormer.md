# iFormer 系列

## 目录

- [1. 模型介绍与指标](#1)
- [2. 环境、数据和预训练权重](#2)
- [3. 单张图片快速体验](#3)
- [4. 模型训练与评估](#4)
- [5. 权重转换与精度对齐](#5)
- [6. 推理部署](#6)
- [7. 参考文献](#7)

<a name="1"></a>

## 1. 模型介绍与指标

iFormer（Inception Transformer）是 NeurIPS 2022 提出的视觉骨干网络。模型通过 Inception token mixer 结合池化、深度卷积与自注意力，分别处理高频局部信息和低频全局信息，并在不同深度调整高、低频分支的通道比例。本文介绍其在 ImageNet-1K 图像分类任务中的 PaddleClas 实现。

- [论文：Inception Transformer](https://arxiv.org/abs/2205.12956)
- [官方 PyTorch 实现及原始权重](https://github.com/sail-sg/iFormer)
- [Paddle 模型实现](../../../../ppcls/arch/backbone/model_zoo/iformer.py)

### 1.1 支持的模型

Small、Base、Large 分别提供 224 和 384 两种输入分辨率，共六份配置。配置文件名以 `iFormer` 开头，`Arch.name` 和权重文件名以 `iformer` 开头，注意大小写。

| 模型名称（Arch.name） | 输入尺寸 | 配置文件 | 转换后的 Paddle 权重文件 |
| --- | --- | --- | --- |
| iformer_small | 224 × 224 | [iFormer_small.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_small.yaml) | `pretrained/iformer_small.pdparams` |
| iformer_small_384 | 384 × 384 | [iFormer_small_384.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_small_384.yaml) | `pretrained/iformer_small_384.pdparams` |
| iformer_base | 224 × 224 | [iFormer_base.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_base.yaml) | `pretrained/iformer_base.pdparams` |
| iformer_base_384 | 384 × 384 | [iFormer_base_384.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_base_384.yaml) | `pretrained/iformer_base_384.pdparams` |
| iformer_large | 224 × 224 | [iFormer_large.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_large.yaml) | `pretrained/iformer_large.pdparams` |
| iformer_large_384 | 384 × 384 | [iFormer_large_384.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_large_384.yaml) | `pretrained/iformer_large_384.pdparams` |

### 1.2 ImageNet-1K 验证结果

以下数值为 2026-12-07 在 ImageNet-1K 完整验证集 50,000 张图片上的实测结果，单位为百分比。PyTorch 与 Paddle 使用各自对应的同一份官方权重和完全相同的预处理。

| 模型 | 官方报告 Top-1 | PyTorch Top-1 | Paddle Top-1 | PyTorch Top-5 | Paddle Top-5 | Top-1 预测一致率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| iformer_small | 83.4 | 83.366 | 83.366 | 96.550 | 96.550 | 100% |
| iformer_small_384 | 84.6 | 84.628 | 84.628 | 97.220 | 97.220 | 100% |
| iformer_base | 84.6 | 84.614 | 84.614 | 96.964 | 96.964 | 100% |
| iformer_base_384 | 85.7 | 85.702 | 85.702 | 97.620 | 97.620 | 100% |
| iformer_large | 84.8 | 84.734 | 84.734 | 97.016 | 97.016 | 100% |
| iformer_large_384 | 85.8 | 85.834 | 85.834 | 97.560 | 97.560 | 100% |

官方报告列摘自官方仓库，仅作参考；对齐判断以同一评估流程下两套框架的实测结果为依据。每个模型在 50,000 张图片上均无 Top-1 预测分歧。可审阅的样本数、正确预测数、权重 SHA256 和数值检查结果见 [精度对齐记录](iFormer_alignment.json)。这些结果来自官方预训练权重转换，尚未完成 Paddle 从头训练或训练过程精度对齐。

<a name="2"></a>

## 2. 环境、数据和预训练权重

### 2.1 环境准备

请先按照 [PaddleClas 环境准备](../../installation.md) 安装适合本机 CUDA 环境的 PaddlePaddle，再在包含本模型代码和六份配置的 PaddleClas 源码根目录安装依赖：

```bash
cd PaddleClas
python -m pip install -r requirements.txt
python -m pip install -e .
python -c "import paddle; print(paddle.__version__); paddle.utils.run_check()"
```

本次 GPU 验证环境为 Linux、Python 3.10、PaddlePaddle GPU 3.0.0、CUDA 11.8、NVIDIA A100 40GB、NumPy 1.26.4。PyTorch 2.2.2+cu118 和 timm 0.6.13 用于原框架对照，普通 Paddle 推理不需要安装 PyTorch。

本文所有 `python tools/...` 命令均在 PaddleClas 源码根目录执行，并使用安装了 PaddleClas 依赖的 Python 环境。当前迁移服务器可使用 `source ../.venv-paddleclas/bin/activate` 激活已准备好的环境。

### 2.2 权重准备

将匹配模型和分辨率的 `.pdparams` 文件放入 PaddleClas 根目录的 `pretrained/` 中，文件名见 1.1 节。当前迁移工作目录 `/data2/baidu_98_iformer/PaddleClas/pretrained/` 已保存全部六份转换后的权重。

`.pth` 是官方 PyTorch 权重，不能直接作为 Paddle 的 `Global.pretrained_model`。当前实现尚未配置自动下载地址，需显式传入本地转换权重；公开下载地址尚待发布，不要将表中的本地文件名当成下载链接。

### 2.3 数据准备

单张图片预测可以直接使用仓库自带的示例图片，无需下载 ImageNet。评估需要 ImageNet-1K 验证集，训练还需要训练集。数据准备通用说明见 [ResNet 模型训练、评估和预测](ResNet.md#3-模型训练评估和预测)。

按照 YAML 默认配置，可将数据组织为：

```text
dataset/ILSVRC2012/
├── train/
│   └── n01440764/...
├── val/
│   └── n01440764/...
├── train_list.txt
└── val_list.txt
```

每行标注格式为 `相对图片路径 类别编号`，类别编号为 `0` 到 `999`，必须与官方 ImageNet 类别顺序对应。相对路径从 `DataLoader.Train.dataset.image_root` 或 `DataLoader.Eval.dataset.image_root` 开始解析，例如：

```text
val/n01440764/ILSVRC2012_val_00000293.JPEG 0
```

该行仅用于说明清单格式，实际路径和标签以数据集标注为准。数据保存在其他目录时，用 `-o DataLoader.Eval.dataset.image_root=...` 和 `-o DataLoader.Eval.dataset.cls_label_path=...` 覆盖默认路径；训练集对应配置在 `DataLoader.Train.dataset` 下。

<a name="3"></a>

## 3. 单张图片快速体验

准备 `pretrained/iformer_small.pdparams` 后执行：

```bash
python tools/infer.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small.yaml \
  -o Global.pretrained_model=pretrained/iformer_small \
  -o Infer.infer_imgs=docs/images/inference_deployment/whl_demo.jpg \
  -o Infer.batch_size=1
```

命令输出图片的 Top-5 类别编号、类别名称和分数。预测自己的图片时替换 `Infer.infer_imgs`。如使用 CPU，在命令中增加 `-o Global.device=cpu`。

切换其他规格时，同时替换 YAML 和 `Global.pretrained_model`，例如 Base/384：

```bash
python tools/infer.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_base_384.yaml \
  -o Global.pretrained_model=pretrained/iformer_base_384 \
  -o Infer.infer_imgs=docs/images/inference_deployment/whl_demo.jpg \
  -o Infer.batch_size=1
```

<a name="4"></a>

## 4. 模型训练与评估

### 4.1 评估预训练模型

以 Small/224 和默认数据目录为例：

```bash
NVIDIA_TF32_OVERRIDE=0 python tools/eval.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small.yaml \
  -o Global.pretrained_model=pretrained/iformer_small \
  -o DataLoader.Eval.sampler.batch_size=32
```

输出包含 Top-1 和 Top-5 准确率。其他五种规格使用相同命令结构，同步替换配置及权重。显存不足时降低评估 batch size。

当前迁移服务器使用以下数据路径，例如 Base/224：

```bash
NVIDIA_TF32_OVERRIDE=0 python tools/eval.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_base.yaml \
  -o Global.pretrained_model=pretrained/iformer_base \
  -o DataLoader.Eval.dataset.image_root=../data/extracted/ILSVRC2012_val \
  -o DataLoader.Eval.dataset.cls_label_path=../data/extracted/ILSVRC2012_val/val_list.txt \
  -o DataLoader.Eval.sampler.batch_size=32
```

**评估口径：** 本文 1.2 节的跨框架对齐结果采用已验证与官方 timm 等价的共享预处理。标准 `tools/eval.py` 使用 YAML 中的 PaddleClas 预处理，其缩放和中心裁剪取整细节可能产生小幅精度差异；两种流程的数值不可直接混为同一次评估结果。

### 4.2 224 分辨率训练

准备训练集及验证集后，单卡训练命令为：

```bash
python tools/train.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small.yaml \
  -o Global.output_dir=output/iformer_small
```

八卡训练命令示例：

```bash
python -m paddle.distributed.launch --gpus="0,1,2,3,4,5,6,7" \
  tools/train.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small.yaml \
  -o Global.output_dir=output/iformer_small
```

224 配置提供 300 epoch、AdamW、余弦学习率调度及 warmup 等训练设置。`DataLoader.Train.sampler.batch_size` 是每卡 batch size；改变 GPU 数量或每卡 batch size 后，应重新确定学习率等训练超参数。单卡启动命令用于说明训练入口，不代表已经验证单卡可复现官方训练指标。

### 4.3 384 分辨率微调

384 配置提供 20 epoch 微调设置，应使用兼容的预训练权重初始化。下面示例在已转换的 384 权重上继续训练：

```bash
python tools/train.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small_384.yaml \
  -o Global.pretrained_model=pretrained/iformer_small_384 \
  -o Global.output_dir=output/iformer_small_384
```

若复现官方的“224 预训练后升至 384 微调”流程，需先将 224 Paddle 权重的四个位置编码插值到目标模型网格，不能直接加载未适配的 224 权重。上面的继续训练示例不等同于复现这一完整流程。新增训练配置尚未完成全流程训练验证。

<a name="5"></a>

## 5. 权重转换与精度对齐

本次转换与验证包含：

1. 使用 SHA256 校验官方权重文件，按参数名称及形状映射到 Paddle；对 Linear 权重转置，并转换 BatchNorm 运行统计量。
2. 对 384 权重的位置编码使用官方 `_get_pos_embed` 对应的双线性插值，设置 `align_corners=False`，并检查原始 PyTorch 模型和适配后模型的前向等价性。
3. 在 CPU 上使用同一随机输入比较 logits，容差为 `atol=1e-4`、`rtol=1e-4`，并检查 Top-1 相同。
4. 在 A100 上用 FP32、关闭 TF32，对两个框架分别运行完整的 50,000 张 ImageNet-1K 验证图片，比较 Top-1、Top-5 和逐图 Top-1 预测。

共享预处理使用 Pillow RGB、双三次短边缩放、中心裁剪及 ImageNet 均值 `[0.485, 0.456, 0.406]` 和标准差 `[0.229, 0.224, 0.225]`。224 模型短边缩放至 248，384 模型短边缩放至 384；长边尺寸向下取整，中心裁剪偏移使用 `round`。已逐像素检查该流程与官方 timm 预处理一致。

通过标准为 Top-1、Top-5 差值均不超过 0.1 个百分点，且逐图 Top-1 预测一致率至少为 99.5%；本次六种模型的准确率差值均为 0，一致率均为 100%。这不要求两套框架的浮点 logits 逐位相同。

本次迁移工作目录还保留了完整转换与对齐脚本及日志：

```text
/data2/baidu_98_iformer/
├── convert_iformer/
│   ├── run_all_alignment.py
│   ├── alignment_worker.py
│   ├── alignment_common.py
│   └── alignment/
│       ├── README.md
│       ├── summary.json
│       └── iformer_*/alignment_report.json
└── PaddleClas/pretrained/iformer_*.pdparams
```

上述脚本位于迁移工作目录中，不属于当前 PaddleClas 仓库内置工具。完整复核记录另存于 `iformer_alignment_results_20261207.tar.gz`；仓库中保留便于审阅的 [精度对齐记录](iFormer_alignment.json)。训练损失曲线、梯度、优化器更新及完整训练最终精度对齐尚未完成。

<a name="6"></a>

## 6. 推理部署

第 3 节提供的是 Paddle 动态图图片预测。模型导出及 Paddle Inference 的通用操作见 [ResNet 推理模型准备](ResNet.md#41-推理模型准备) 和 [Python 预测引擎推理](ResNet.md#42-基于-python-预测引擎推理)。iFormer 的静态图导出、TensorRT、ONNX 和 CINN 部署尚未在本次工作中验证。

<a name="7"></a>

## 7. 参考文献

```bibtex
@inproceedings{si2022inception,
  title={Inception Transformer},
  author={Chenyang Si and Weihao Yu and Pan Zhou and Yichen Zhou and Xinchao Wang and Shuicheng Yan},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```

# iFormer 系列

## 目录

- [1. 模型介绍](#1)
- [2. 模型快速体验](#2)
- [3. 模型训练、评估和预测](#3)
- [4. 模型推理部署](#4)

<a name="1"></a>

## 1. 模型介绍

### 1.1 模型简介

iFormer（Inception Transformer）是 NeurIPS 2022 提出的视觉骨干网络。模型通过 Inception token mixer 结合池化、深度卷积与自注意力，分别提取高频局部信息和低频全局信息，并在不同深度调整高、低频分支的通道比例。[论文地址](https://arxiv.org/abs/2205.12956)，[官方实现](https://github.com/sail-sg/iFormer)。

PaddleClas 提供 Small、Base、Large 三种规模，分别支持 224 和 384 两种输入分辨率，配置位于 `ppcls/configs/ImageNet/iFormer/`。

### 1.2 模型指标

| 模型 | 输入尺寸 | Top-1 (%) | Top-5 (%) | Reference Top-1 (%) | 配置文件 | 预训练权重 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| iformer_small | 224 × 224 | 83.366 | 96.550 | 83.4 | [iFormer_small.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_small.yaml) | [下载](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/iformer_small.pdparams) |
| iformer_small_384 | 384 × 384 | 84.628 | 97.220 | 84.6 | [iFormer_small_384.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_small_384.yaml) | [下载](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/iformer_small_384.pdparams) |
| iformer_base | 224 × 224 | 84.614 | 96.964 | 84.6 | [iFormer_base.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_base.yaml) | [下载](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/iformer_base.pdparams) |
| iformer_base_384 | 384 × 384 | 85.702 | 97.620 | 85.7 | [iFormer_base_384.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_base_384.yaml) | [下载](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/iformer_base_384.pdparams) |
| iformer_large | 224 × 224 | 84.734 | 97.016 | 84.8 | [iFormer_large.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_large.yaml) | [下载](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/iformer_large.pdparams) |
| iformer_large_384 | 384 × 384 | 85.834 | 97.560 | 85.8 | [iFormer_large_384.yaml](../../../../ppcls/configs/ImageNet/iFormer/iFormer_large_384.yaml) | [下载](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/iformer_large_384.pdparams) |

预训练权重由官方 PyTorch 权重转换得到。上表在完整 ImageNet-1K 验证集上采用与官方 timm 一致的预处理评估；标准 YAML 入口的缩放、裁剪取整细节可能使结果略有差异。

<a name="2"></a>

## 2. 模型快速体验

按照 [环境准备](../../installation.md) 安装 PaddlePaddle 和 PaddleClas。以下命令均在 PaddleClas 源码根目录执行，以 Small/224 为例，将对应的 Paddle 权重保存为 `pretrained/iformer_small.pdparams`：

```bash
mkdir -p pretrained
wget -P pretrained https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/iformer_small.pdparams

python tools/infer.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small.yaml \
  -o Global.pretrained_model=pretrained/iformer_small \
  -o Infer.infer_imgs=docs/images/inference_deployment/whl_demo.jpg \
  -o Infer.batch_size=1
```

输出为图片的 Top-5 类别及分数。预测自己的图片时替换 `Infer.infer_imgs`；切换模型时同时替换 YAML 和权重路径。

<a name="3"></a>

## 3. 模型训练、评估和预测

### 3.1 数据准备

训练和评估使用 ImageNet-1K 数据集，默认数据目录为 `dataset/ILSVRC2012/`，标注文件分别为 `train_list.txt` 和 `val_list.txt`。每行格式为 `相对图片路径 类别编号`，类别编号为 0–999。完整数据准备流程见 [ResNet 模型训练、评估和预测](ResNet.md#3-模型训练评估和预测)。

数据存放在其他目录时，通过 `DataLoader.Train.dataset` 和 `DataLoader.Eval.dataset` 中的 `image_root`、`cls_label_path` 设置路径。

### 3.2 模型训练

224 分辨率配置采用 300 epoch 训练设置，以 Small 为例：

```bash
python -m paddle.distributed.launch --gpus="0,1,2,3,4,5,6,7" \
  tools/train.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small.yaml \
  -o Global.output_dir=output/iformer_small
```

`DataLoader.Train.sampler.batch_size` 为每卡 batch size，调整 GPU 数量或 batch size 时应相应调整学习率。

384 分辨率配置采用 20 epoch 微调设置，使用匹配分辨率的 Paddle 权重初始化：

```bash
python tools/train.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small_384.yaml \
  -o Global.pretrained_model=pretrained/iformer_small_384 \
  -o Global.output_dir=output/iformer_small_384
```

从 224 权重开始进行 384 微调时，需先插值位置编码以匹配目标模型网格。

### 3.3 模型评估

```bash
python tools/eval.py \
  -c ppcls/configs/ImageNet/iFormer/iFormer_small.yaml \
  -o Global.pretrained_model=pretrained/iformer_small \
  -o DataLoader.Eval.sampler.batch_size=32
```

评估结果包含 Top-1 和 Top-5 准确率。图片预测命令见第 2 节。

<a name="4"></a>

## 4. 模型推理部署

模型导出与部署流程可参考 [推理模型准备](ResNet.md#41-推理模型准备) 和 [基于 Python 预测引擎推理](ResNet.md#42-基于-python-预测引擎推理)。

# InceptionNeXt 系列
-----

## 目录

- [1. 模型介绍](#1)
    - [1.1 模型简介](#1.1)
    - [1.2 模型指标](#1.2)
- [2. 模型快速体验](#2)
- [3. 模型训练、评估和预测](#3)
- [4. 模型推理部署](#4)
  - [4.1 推理模型准备](#4.1)
  - [4.2 基于 Python 预测引擎推理](#4.2)
  - [4.3 基于 C++ 预测引擎推理](#4.3)
  - [4.4 服务化部署](#4.4)
  - [4.5 端侧部署](#4.5)
  - [4.6 Paddle2ONNX 模型转换与预测](#4.6)

<a name='1'></a>

## 1. 模型介绍

<a name='1.1'></a>

### 1.1 模型简介

[InceptionNeXt](https://arxiv.org/abs/2303.16900)（CVPR 2024）在 ConvNeXt 的 MetaNeXt 结构基础上，将大核深度可分离卷积分解为 Inception 式的四个并行分支：恒等映射、3x3 小方核卷积，以及 1xk 和 kx1 两个正交带状卷积。只有一小部分通道参与卷积计算，从而在保持大感受野的同时显著提升了训练和推理吞吐，在精度与速度之间取得了更好的平衡。

PaddleClas 当前已支持 `InceptionNeXt_atto`、`InceptionNeXt_tiny`、`InceptionNeXt_small`、`InceptionNeXt_base`、`InceptionNeXt_base_384` 五个变体，并提供对应的 ImageNet 训练配置。

<a name='1.2'></a>

### 1.2 模型指标

| Models | Top1 | Top5 | Reference<br>top1 | Reference<br>top5 | FLOPs<br>(G) | Params<br>(M) | 预训练模型下载地址 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| InceptionNeXt_atto | 0.7535 | 0.9256 | 0.753 | - | 0.509 | 4.16 | [下载链接](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_atto_pretrained.pdparams) |
| InceptionNeXt_tiny | 0.8245 | 0.9602 | 0.823 | - | 4.207 | 28.07 | [下载链接](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_tiny_pretrained.pdparams) |
| InceptionNeXt_small | 0.8357 | 0.9660 | 0.835 | - | 8.384 | 49.40 | [下载链接](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_small_pretrained.pdparams) |
| InceptionNeXt_base | 0.8403 | 0.9679 | 0.840 | - | 14.878 | 86.71 | [下载链接](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_base_pretrained.pdparams) |
| InceptionNeXt_base_384 | 0.8522 | 0.9744 | 0.852 | - | 43.712 | 86.71 | [下载链接](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_base_384_pretrained.pdparams) |

**备注：**
1. Reference Top1 指标来自 InceptionNeXt 官方仓库公开结果（保留一位小数）。
2. FLOPs/Params 基于 PaddleClas 当前实现，通过 `paddle.flops()` 统计，输入分辨率为 `224x224`（`InceptionNeXt_base_384` 为 `384x384`）。
3. PaddleClas 所提供的该系列模型的预训练模型权重，均是基于其官方提供的权重转得。
4. `InceptionNeXt_atto` 官方训练使用 `rand-m5-inc1-mstd101`（timm 中表示 magnitude 在 [0, 5] 内均匀采样），PaddleClas 的 `TimmAutoAugment` 不支持均匀采样，配置中使用均值、方差相近的 `rand-m3-mstd1.5-inc1`。
5. `InceptionNeXt_base_384` 由 `InceptionNeXt_base` 在 384 分辨率下微调 30 个 epoch 得到，训练时需通过 `Global.pretrained_model` 指定 `InceptionNeXt_base` 的权重。

<a name="2"></a>

## 2. 模型快速体验

安装 paddlepaddle 和 paddleclas 即可快速对图片进行预测，体验方法可以参考[ResNet50 模型快速体验](./ResNet.md#2-模型快速体验)。

<a name="3"></a>

## 3. 模型训练、评估和预测

此部分内容包括训练环境配置、ImageNet数据的准备、该模型在 ImageNet 上的训练、评估、预测等内容。在 `ppcls/configs/ImageNet/InceptionNeXt/` 中提供了该模型的训练配置，启动训练方法可以参考：[ResNet50 模型训练、评估和预测](./ResNet.md#3-模型训练评估和预测)。

**备注：** 配置文件默认按 8 卡设置：`InceptionNeXt_tiny/small/base` 为 8 卡 x 128 x `update_freq` 4，总 batch size 4096；`InceptionNeXt_atto` 为 8 卡 x 160，总 batch size 1280；`InceptionNeXt_base_384` 为 8 卡 x 32 x `update_freq` 4，总 batch size 1024。卡数变化时请相应调整 batch size、`Global.update_freq` 或学习率。

示例：

```bash
# 训练
python3 -m paddle.distributed.launch --gpus="0,1,2,3,4,5,6,7" tools/train.py \
    -c ppcls/configs/ImageNet/InceptionNeXt/InceptionNeXt_tiny.yaml

# 评估（以本地权重为例）
python3 tools/eval.py \
    -c ppcls/configs/ImageNet/InceptionNeXt/InceptionNeXt_tiny.yaml \
    -o Global.pretrained_model=/path/to/InceptionNeXt_tiny_pretrained

# 模型预测
python3 tools/infer.py \
    -c ppcls/configs/ImageNet/InceptionNeXt/InceptionNeXt_tiny.yaml \
    -o Global.pretrained_model=/path/to/InceptionNeXt_tiny_pretrained
```

<a name="4"></a>

## 4. 模型推理部署

<a name="4.1"></a>

### 4.1 推理模型准备

Paddle Inference 是飞桨的原生推理库，作用于服务器端和云端，提供高性能的推理能力。相比于直接基于预训练模型进行预测，Paddle Inference 可使用 MKLDNN、CUDNN、TensorRT 进行预测加速，从而实现更优的推理性能。更多关于 Paddle Inference 推理引擎的介绍，可以参考 [Paddle Inference 官网教程](https://www.paddlepaddle.org.cn/documentation/docs/zh/guides/infer/inference/inference_cn.html)。

Inference 的获取可以参考 [ResNet50 推理模型准备](./ResNet.md#41-推理模型准备) 。

```bash
python3 tools/export_model.py \
    -c ppcls/configs/ImageNet/InceptionNeXt/InceptionNeXt_tiny.yaml \
    -o Global.pretrained_model=/path/to/InceptionNeXt_tiny_pretrained \
    -o Global.save_inference_dir=./inference/InceptionNeXt_tiny \
    -o Global.export_with_pir=True
```

<a name="4.2"></a>

### 4.2 基于 Python 预测引擎推理

PaddleClas 提供了基于 Python 预测引擎推理的示例。您可以参考 [ResNet50 基于 Python 预测引擎推理](./ResNet.md#42-基于-python-预测引擎推理) 。

**备注：** `deploy/configs/inference_cls.yaml` 中默认的预处理尺寸为 `resize_short=256`、`CropImage.size=224`，与 224 分辨率模型的评估尺寸一致；`InceptionNeXt_base_384` 需设置 `-o PreProcess.transform_ops.0.ResizeImage.resize_short=384 -o PreProcess.transform_ops.1.CropImage.size=384`。

<a name="4.3"></a>

### 4.3 基于 C++ 预测引擎推理

PaddleClas 提供了基于 C++ 预测引擎推理的示例，您可以参考 [服务器端 C++ 预测](../../deployment/image_classification/cpp/linux.md) 来完成相应的推理部署。如果您使用的是 Windows 平台，可以参考 [基于 Visual Studio 2019 Community CMake 编译指南](../../deployment/image_classification/cpp/windows.md) 完成相应的预测库编译和模型预测工作。

<a name="4.4"></a>

### 4.4 服务化部署

Paddle Serving 提供高性能、灵活易用的工业级在线推理服务。Paddle Serving 支持 RESTful、gRPC、bRPC 等多种协议，提供多种异构硬件和多种操作系统环境下推理解决方案。更多关于 Paddle Serving 的介绍，可以参考 [Paddle Serving 代码仓库](https://github.com/PaddlePaddle/Serving)。

PaddleClas 提供了基于 Paddle Serving 来完成模型服务化部署的示例，您可以参考 [模型服务化部署](../../deployment/image_classification/paddle_serving.md) 来完成相应的部署工作。

<a name="4.5"></a>

### 4.5 端侧部署

Paddle Lite 是一个高性能、轻量级、灵活性强且易于扩展的深度学习推理框架，定位于支持包括移动端、嵌入式以及服务器端在内的多硬件平台。更多关于 Paddle Lite 的介绍，可以参考 [Paddle Lite 代码仓库](https://github.com/PaddlePaddle/Paddle-Lite)。

PaddleClas 提供了基于 Paddle Lite 来完成模型端侧部署的示例，您可以参考 [端侧部署](../../deployment/image_classification/paddle_lite.md) 来完成相应的部署工作。

<a name="4.6"></a>

### 4.6 Paddle2ONNX 模型转换与预测

Paddle2ONNX 支持将 PaddlePaddle 模型格式转化到 ONNX 模型格式。通过 ONNX 可以完成将 Paddle 模型到多种推理引擎的部署，包括 TensorRT/OpenVINO/MNN/TNN/NCNN，以及其它对 ONNX 开源格式进行支持的推理引擎或硬件。更多关于 Paddle2ONNX 的介绍，可以参考 [Paddle2ONNX 代码仓库](https://github.com/PaddlePaddle/Paddle2ONNX)。

PaddleClas 提供了基于 Paddle2ONNX 来完成 inference 模型转换 ONNX 模型并作推理预测的示例，您可以参考 [Paddle2ONNX 模型转换与预测](../../deployment/image_classification/paddle2onnx.md) 来完成相应的部署工作。

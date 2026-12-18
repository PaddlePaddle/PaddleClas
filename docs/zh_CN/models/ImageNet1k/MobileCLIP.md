# MobileCLIP2

## 目录

- [1. 模型介绍](#1-模型介绍)
- [2. 模型结构](#2-模型结构)
- [3. 模型精度](#3-模型精度)
- [4. 模型权重](#4-模型权重)
- [5. 配置文件](#5-配置文件)
- [6. 参考文献](#6-参考文献)

<a name="1"></a>

## 1. 模型介绍

MobileCLIP2 是 Apple 提出的高效图文多模态模型系列，为 MobileCLIP 的升级版本，通过多模态强化训练（Multi-Modal Reinforced Training）在保持低延迟、小参数量的同时提升零样本图文检索与分类性能。

本实现为 MobileCLIP2 的 PaddlePaddle 版本，代码位于 `ppcls/arch/backbone/model_zoo/mobileclip.py`（单文件组网），支持以下 6 个变体：

- `MobileCLIP2_S0`
- `MobileCLIP2_S2`
- `MobileCLIP2_B`
- `MobileCLIP2_S3`
- `MobileCLIP2_L14`
- `MobileCLIP2_S4`

<a name="2"></a>

## 2. 模型结构

- **图像编码器**：
  - `MobileCLIP2_S0` / `S2` / `S3` / `S4`：基于 FastViT 的可重参数化 MCi 骨干网络，包含 MobileOne / RepMixer / 大核卷积（ReparamLargeKernelConv）/ 注意力等结构；
  - `MobileCLIP2_B`：ViT-B/16；
  - `MobileCLIP2_L14`：ViT-L/14。
- **文本编码器**：采用 CLIP 风格的 Transformer 编码器，上下文长度为 77，词表大小为 49408，取 EOT 位置输出作为文本特征。
- **图文对齐**：对图像特征与文本特征分别做 L2 归一化，使用可学习的 `logit_scale`（指数化并截断至 100）计算图文相似度。

<a name="3"></a>

## 3. 模型精度

ImageNet-1K Zero-Shot Top-1 精度如下（PaddleClas 实测值基于 50,000 张 ImageNet-1K 验证集，按官方评估协议使用 80 条 prompt 模板生成文本原型）：

| 模型 | # Seen Samples (B) | 参数量 (M, img + txt) | 延迟 (ms, img + txt) | IN-1k Zero-Shot Top-1（参考） | PaddleClas 实测 Top-1 |
| --- | :---: | :---: | :---: | :---: | :---: |
| MobileCLIP2-S0 | 13 | 11.4 + 63.4 | 1.5 + 3.3 | 71.5 | 71.55 |
| MobileCLIP2-S2 | 13 | 35.7 + 63.4 | 3.6 + 3.3 | 77.2 | 77.26 |
| MobileCLIP2-B | 13 | 86.3 + 63.4 | 10.4 + 3.3 | 79.4 | 79.39 |
| MobileCLIP2-S3 | 13 | 125.1 + 123.6 | 8.0 + 6.6 | 80.7 | 80.70 |
| MobileCLIP2-L/14 | 13 | 304.3 + 123.6 | 57.9 + 6.6 | 81.9 | 81.89 |
| MobileCLIP2-S4 | 13 | 321.6 + 123.6 | 19.6 + 6.6 | 81.9 | 81.86 |

**说明**：

- 参考精度与延迟、参数量来自 MobileCLIP2 官方论文及模型表；
- PaddleClas 实测精度使用官方权重转换后的 Paddle 权重评估得到，6 个变体与参考值的偏差均在 ±0.06 以内；
- 图像预处理：`MobileCLIP2_S0` / `S2` / `B` 使用双线性缩放并直接送入 `[0, 1]` 像素；`MobileCLIP2_S3` / `S4` / `L14` 使用 bicubic 缩放并按 CLIP 均值方差归一化（`mean=[0.48145466, 0.4578275, 0.40821073]`，`std=[0.26862954, 0.26130258, 0.27577711]`）。

<a name="4"></a>

## 4. 模型权重

权重已转换为 PaddleClas 兼容格式（`pdparams`），包含图像编码器与文本编码器参数：

| 模型 | 权重文件 | 权重地址 |
| --- | --- | --- |
| MobileCLIP2-S0 | `MobileCLIP2_S0.pdparams` | 待补充（星河社区） |
| MobileCLIP2-S2 | `MobileCLIP2_S2.pdparams` | 待补充（星河社区） |
| MobileCLIP2-B | `MobileCLIP2_B.pdparams` | 待补充（星河社区） |
| MobileCLIP2-S3 | `MobileCLIP2_S3.pdparams` | 待补充（星河社区） |
| MobileCLIP2-L/14 | `MobileCLIP2_L14.pdparams` | 待补充（星河社区） |
| MobileCLIP2-S4 | `MobileCLIP2_S4.pdparams` | 待补充（星河社区） |

**备注**：星河社区（AI Studio）公开页暂不支持匿名直链下载，加载权重时请先将权重下载到本地，再将本地路径传入 `pretrained` 参数。

<a name="5"></a>

## 5. 配置文件

- `ppcls/configs/ImageNet/MobileCLIP/mobileclip_s0.yaml`

<a name="6"></a>

## 6. 参考文献

```bibtex
@article{faghri2025mobileclip2,
  title={Mobile{CLIP}2: Improving Multi-Modal Reinforced Training},
  author={Fartash Faghri and Pavan Kumar Anasosalu Vasu and Cem Koc and
  Vaishaal Shankar and Alexander T Toshev and Oncel Tuzel and Hadi
  Pouransari},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2025},
  url={https://openreview.net/forum?id=WeF9zolng8},
  note={Featured Certification}
}

@InProceedings{vasu2024mobileclip,
  author = {Vasu, Pavan Kumar Anasosalu and Pouransari, Hadi and Faghri, Fartash and Vemulapalli, Raviteja and Tuzel, Oncel},
  title = {MobileCLIP: Fast Image-Text Models through Multi-Modal Reinforced Training},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month = {June},
  year = {2024},
}
```

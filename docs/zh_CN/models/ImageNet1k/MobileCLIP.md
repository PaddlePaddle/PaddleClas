# MobileCLIP

[MobileCLIP](https://arxiv.org/abs/2311.17049) 是 Apple 提出的轻量级图文模型。本实现支持第一代 S0、S1、S2、B 和 B-LT，基于[官方代码](https://github.com/apple-aiml-research/ml-mobileclip)的重参数化结构。

| 型号 | PaddleClas 模型名 | 图像分辨率 | 特征维度 |
| --- | --- | --- | --- |
| S0 | MobileCLIP_S0 | 256 | 512 |
| S1 | MobileCLIP_S1 | 256 | 512 |
| S2 | MobileCLIP_S2 | 256 | 512 |
| B | MobileCLIP_B | 224 | 512 |
| B-LT | MobileCLIP_B_LT | 224 | 512 |

分类模型使用 PaddleClas 的训练、评估和导出入口，`class_num=0` 返回图像特征，`class_num>0` 添加分类头。完整图文模型通过 `MobileCLIP` 类提供。

## 预训练权重

五个分类模型均支持 `pretrained=True`，通过 PaddleClas 公共的 `load_dygraph_pretrain` 下载并加载对应图像编码器；也可以传入本地 `.pdparams` 路径。权重由 Apple 官方第一代 checkpoint 转换，采用已融合的推理结构，输出 512 维图像特征。

| PaddleClas 模型名 | 图像编码器权重 |
| --- | --- |
| MobileCLIP_S0 | [mobileclip_s0_image.pdparams](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/mobileclip_s0_image.pdparams) |
| MobileCLIP_S1 | [mobileclip_s1_image.pdparams](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/mobileclip_s1_image.pdparams) |
| MobileCLIP_S2 | [mobileclip_s2_image.pdparams](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/mobileclip_s2_image.pdparams) |
| MobileCLIP_B | [mobileclip_b_image.pdparams](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/mobileclip_b_image.pdparams) |
| MobileCLIP_B_LT | [mobileclip_blt_image.pdparams](https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/mobileclip_blt_image.pdparams) |

上表使用 Paddle 官方 BOS 托管的图像编码器权重。权重保留 Apple ML Research Model License，完整条款见 [第三方许可文件](MobileCLIP_THIRD_PARTY_LICENSES.txt)。

下载后可使用 `sha256sum mobileclip_*_image.pdparams` 核对文件：

```text
e5c94b4cc25836acde1dc6e1da3220fd76a5f4c65e0641f974d1a5770132e7ec  mobileclip_s0_image.pdparams
0ede7db20f4d975b56150711a595e86f9fad83de4170a365b3cf5b83e6a718ae  mobileclip_s1_image.pdparams
fda202ab2968192a5e0c1fba09146c4f21588fcc5203eb4bd4aa2c58d4eb5115  mobileclip_s2_image.pdparams
92fd309d5d751ee0c3dd3b8097caed3fd6d44355c777b0e308516a63a636e408  mobileclip_b_image.pdparams
5521cf24bdd6ad1db5ff78e6a489d3aca736a9df70e5c0d751ecb6b361a5314c  mobileclip_blt_image.pdparams
```

```python
from ppcls.arch.backbone import MobileCLIP_S0
from ppcls.utils import logger

logger.init_logger()
# 下载图像编码器预训练权重，返回 512 维特征。
model = MobileCLIP_S0(pretrained=True, class_num=0)
# 使用本地权重，并为 1000 类分类任务添加随机初始化的分类头。
classifier = MobileCLIP_S0(pretrained="mobileclip_s0_image.pdparams", class_num=1000)
```

这些 checkpoint 仅包含 `image_encoder.*` 参数，不包含 `head.weight`、`head.bias` 或文本编码器参数。图像编码器中的 512 维投影保留，用于图文特征对齐；它不是 ImageNet 分类头。`class_num=0` 直接返回图像特征；`class_num>0` 时新建的分类头从随机参数开始，需要使用分类数据训练后再评估分类准确率。它们不能直接用于包含文本编码器的完整 `MobileCLIP` 图文模型。`pretrained=False` 从随机参数开始初始化。

## 权重转换说明

转换先在官方 PyTorch 环境中融合推理分支，再映射参数名称和形状，仅转置 Linear 权重，图文投影参数保留原布局。图像编码器权重只保留 `image_encoder.*` 参数。完整图文 checkpoint 还包含文本编码器和温度参数，需与本实现的变体匹配。

已转换权重使用相同 NumPy 随机输入核对原始特征、归一化特征、温度参数和双向图文 Logits，最大绝对误差小于 `1e-4`。实测结果见下文。

## 训练与导出

按 PaddleClas 的 ImageNet 数据格式准备 `dataset/ILSVRC2012`，使用对应配置训练：

```bash
python tools/train.py -c ppcls/configs/MobileCLIP/MobileCLIP_S0.yaml \
  -o Arch.pretrained=True
```

`Arch.pretrained` 通过公共权重加载工具初始化图像编码器，分类头从随机参数开始训练。恢复分类训练使用标准 `Global.checkpoints`。评估和导出使用训练得到的分类权重：

```bash
python tools/eval.py -c ppcls/configs/MobileCLIP/MobileCLIP_S0.yaml \
  -o Arch.pretrained=False -o Global.pretrained_model=output/latest

python tools/export_model.py -c ppcls/configs/MobileCLIP/MobileCLIP_S0.yaml \
  -o Arch.pretrained=False -o Global.pretrained_model=output/latest
```

TIPC 配置位于 `test_tipc/configs/MobileCLIP`，使用仓库现有 TIPC 流程执行。五个模型配置均设置 `Global.export_with_pir: true`，导出 `inference.json` 和 `inference.pdiparams`，部署使用 Paddle 3.3.0。

## 部署预测

训练分类头并导出后，在 `deploy` 目录使用 MobileCLIP 专用配置：

```bash
cd deploy
python python/predict_cls.py -c configs/inference_mobileclip.yaml \
  -o Global.inference_model_dir=../inference \
  -o Global.use_gpu=False
```

该配置使用 RGB、`[0, 1]` 输入，默认分辨率为 S0/S1/S2 的 256。B/B-LT 额外传入 `-o PreProcess.transform_ops.0.ResizeImage.resize_short=224 -o PreProcess.transform_ops.1.CropImage.size=224`。五份 TIPC 配置使用同一部署配置。

`Global.use_new_executor: True` 仅在 MobileCLIP 部署配置中显式开启。公共预测器读取该选项，默认值为 `False`；保留原有 `config.enable_memory_optim()` 调用，仅在显式开启时提前调用 `config.enable_new_executor()`。因此，未配置此选项的其他模型沿用原有预测器流程。

在 Paddle 3.3.0、CPU、`ir_optim=True` 下，MobileCLIP_S0 和 ResNet18 的 PIR 模型均可复现 `Not find predictor_id 0 and pass_name memory_optimize_pass`。Paddle 自动识别 PIR 并选择新执行器的时机晚于旧内存优化的初始化检查；显式提前开启新执行器后，框架会在初始化时关闭不适用的旧优化。模型结构、权重和导出文件无需为此修改。该配置处理针对 PIR 推理初始化，不代表关闭 PIR 执行器自身的内存管理。

Paddle 3.3.0 CPU float32 复测中，五个 MobileCLIP 型号按默认配置重新导出后，均通过专用部署命令和 batch=1、2 的预测器/动态图对照；加上 ResNet18 的 PIR 对照，共 12 项，最大输出绝对误差为 `3.43e-7`。ResNet18 的旧格式模型在新选项未配置和显式为 `False` 时，batch=1、2 均通过，公共预测器的默认逻辑与上游一致。

## 图文推理

此入口需要与变体匹配的完整图文 checkpoint，不能使用上表的 `_image.pdparams`。图像输入为 RGB、NCHW、float32，像素范围 `[0, 1]`。预处理采用双线性等比缩放和中心裁剪，不使用 CLIP 的 mean/std。文本输入为官方 OpenCLIP tokenizer 产生的 int64 token IDs，默认长度为 77。

```python
import paddle
from ppcls.arch.backbone.model_zoo.mobileclip import MobileCLIP

model = MobileCLIP("mobileclip_s0")
model.set_state_dict(paddle.load(
    "path/to/mobileclip_s0.pdparams"))
model.eval()
with paddle.no_grad():
    image_features, text_features, scale = model(images, tokens)
    logits = scale * image_features @ text_features.transpose([1, 0])
```

## 验证结果

CPU float32 环境：Paddle `3.4.0.dev20260228`、PyTorch `2.5.1`、timm `0.9.16`。官方代码版本为 `48faa0fea4b08d74188b3841771aca6ff2c92852`。

五套权重均通过三个随机种子、batch=2 的前向对齐，以及 CPU 导出推理检查。分类训练使用两张固定 ImageNet 样本、1000 类分类头和 AdamW，运行六步：

| 型号 | Logits 最大绝对误差 | 初始 / 最终 Loss |
| --- | --- | --- |
| S0 | 1.23978e-5 | 6.88825 / 1.17533 |
| S1 | 1.04904e-5 | 6.90880 / 1.45180 |
| S2 | 1.52588e-5 | 6.85909 / 1.42821 |
| B | 1.23978e-5 | 7.09592 / 1.03836 |
| B-LT | 1.33514e-5 | 7.17074 / 1.44730 |

五个型号均通过 `lite_train_lite_infer` 的 CPU 训练、评估、导出和部署预测，公共脚本同时通过 ResNet18 回归。`build_model`、图像预训练加载、`class_num=0` 特征提取、自定义类别数和分类 checkpoint 回载接口均已验证。

小样本训练仅验证可训练性；完整 ImageNet 精度和 GPU、AMP、多卡 TIPC 尚未验证。

上游 MIT 许可正文、Apple 原版权声明、实际移植代码涉及的第三方声明以及权重协议见 [MobileCLIP 第三方许可文件](MobileCLIP_THIRD_PARTY_LICENSES.txt)。该文件列明各声明对应的源码，未移植的 DataComp 与 Dataset Reinforcement 数据集训练代码条目已移除。

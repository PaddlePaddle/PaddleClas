# -*- coding: utf-8 -*-
import math
from functools import partial

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

from ....utils.save_load import load_dygraph_pretrain
from .fastvit import FastViT as FastViTStages, RepConditionalPosEnc
from .foundation_vit import VisionTransformer as CLIPVisionTransformer, resize_pos_embed

MODEL_URLS = {}

__all__ = [
    "MobileCLIP2_S0",
    "MobileCLIP2_S2",
    "MobileCLIP2_S3",
    "MobileCLIP2_S4",
    "MobileCLIP2_B",
    "MobileCLIP2_L14",
]


def _load_pretrained(pretrained, model, model_url=None, use_ssld=False):
    if pretrained is False:
        return
    if pretrained is True:
        if not model_url:
            raise ValueError(
                "Pretrained weight url is unavailable, please pass a local path or url to `pretrained`."
            )
        load_dygraph_pretrain(model, model_url, use_ssld=use_ssld)
    elif isinstance(pretrained, str):
        load_dygraph_pretrain(model, pretrained, use_ssld=use_ssld)
    else:
        raise RuntimeError(
            "pretrained type is not available. Please use `string` or `boolean` type."
        )


class SEBlock(nn.Layer):
    def __init__(self, in_channels, rd_ratio=0.0625):
        super().__init__()
        self.reduce = nn.Conv2D(
            in_channels=in_channels,
            out_channels=int(in_channels * rd_ratio),
            kernel_size=1,
            stride=1,
            bias_attr=True,
        )
        self.expand = nn.Conv2D(
            in_channels=int(in_channels * rd_ratio),
            out_channels=in_channels,
            kernel_size=1,
            stride=1,
            bias_attr=True,
        )

    def forward(self, x):
        x_se = F.adaptive_avg_pool2d(x, output_size=[1, 1])
        x_se = self.reduce(x_se)
        x_se = F.relu(x_se)
        x_se = self.expand(x_se)
        x_se = F.sigmoid(x_se)
        return x * x_se


class MobileOneBlock(nn.Layer):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        inference_mode=False,
        use_se=False,
        use_act=True,
        use_scale_branch=True,
        num_conv_branches=1,
        activation=None,
    ):
        super().__init__()
        self.inference_mode = inference_mode
        self.groups = groups
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_conv_branches = num_conv_branches
        self.se = SEBlock(out_channels) if use_se else nn.Identity()
        if use_act:
            self.activation = activation() if activation is not None else nn.GELU()
        else:
            self.activation = nn.Identity()

        if inference_mode:
            self.reparam_conv = nn.Conv2D(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias_attr=True,
            )
        else:
            self.rbr_skip = (
                nn.BatchNorm2D(num_features=in_channels)
                if out_channels == in_channels and stride == 1
                else None
            )
            if num_conv_branches > 0:
                self.rbr_conv = nn.LayerList(
                    [
                        self._conv_bn(kernel_size=kernel_size, padding=padding)
                        for _ in range(num_conv_branches)
                    ]
                )
            else:
                self.rbr_conv = None
            self.rbr_scale = None
            if not isinstance(kernel_size, int):
                kernel_size = kernel_size[0]
            if kernel_size > 1 and use_scale_branch:
                self.rbr_scale = self._conv_bn(kernel_size=1, padding=0)

    def _conv_bn(self, kernel_size, padding):
        return nn.Sequential(
            (
                "conv",
                nn.Conv2D(
                    in_channels=self.in_channels,
                    out_channels=self.out_channels,
                    kernel_size=kernel_size,
                    stride=self.stride,
                    padding=padding,
                    dilation=self.dilation,
                    groups=self.groups,
                    bias_attr=False,
                ),
            ),
            ("bn", nn.BatchNorm2D(num_features=self.out_channels)),
        )

    def forward(self, x):
        if self.inference_mode:
            return self.activation(self.se(self.reparam_conv(x)))

        out = 0
        if self.rbr_skip is not None:
            out = out + self.rbr_skip(x)
        if self.rbr_scale is not None:
            out = out + self.rbr_scale(x)
        if self.rbr_conv is not None:
            for ix in range(self.num_conv_branches):
                out = out + self.rbr_conv[ix](x)
        return self.activation(self.se(out))


class SqueezeExcite(nn.Layer):
    def __init__(self, in_channels, rd_ratio=0.25, rd_divisor=8):
        super().__init__()
        rd_channels = int(in_channels * rd_ratio)
        if rd_channels % rd_divisor:
            rd_channels = ((rd_channels + rd_divisor - 1) // rd_divisor) * rd_divisor
        self.fc1 = nn.Conv2D(in_channels, rd_channels, kernel_size=1, bias_attr=True)
        self.act = nn.ReLU()
        self.fc2 = nn.Conv2D(rd_channels, in_channels, kernel_size=1, bias_attr=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        x_se = x.mean(axis=[2, 3], keepdim=True)
        x_se = self.act(self.fc1(x_se))
        return x * self.gate(self.fc2(x_se))


class ReparamLargeKernelConv(nn.Layer):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        groups,
        small_kernel,
        inference_mode=False,
        use_se=False,
        activation=None,
    ):
        super().__init__()
        self.stride = stride
        self.groups = groups
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation = activation() if activation is not None else nn.GELU()
        self.kernel_size = kernel_size
        self.small_kernel = small_kernel
        self.padding = kernel_size // 2
        self.se = SqueezeExcite(out_channels, rd_ratio=0.25) if use_se else nn.Identity()
        if inference_mode:
            self.lkb_reparam = nn.Conv2D(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=self.padding,
                dilation=1,
                groups=groups,
                bias_attr=True,
            )
        else:
            self.lkb_origin = self._conv_bn(
                kernel_size=kernel_size, padding=self.padding
            )
            if small_kernel is not None:
                self.small_conv = self._conv_bn(
                    kernel_size=small_kernel, padding=small_kernel // 2
                )

    def forward(self, x):
        if hasattr(self, "lkb_reparam"):
            out = self.lkb_reparam(x)
        else:
            out = self.lkb_origin(x)
            if hasattr(self, "small_conv"):
                out = out + self.small_conv(x)
        return self.activation(self.se(out))

    def _conv_bn(self, kernel_size, padding=0):
        return nn.Sequential(
            (
                "conv",
                nn.Conv2D(
                    in_channels=self.in_channels,
                    out_channels=self.out_channels,
                    kernel_size=kernel_size,
                    stride=self.stride,
                    padding=padding,
                    groups=self.groups,
                    bias_attr=False,
                ),
            ),
            ("bn", nn.BatchNorm2D(num_features=self.out_channels)),
        )


def convolutional_stem(in_channels, out_channels, inference_mode=False):
    return nn.Sequential(
        MobileOneBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=1,
            inference_mode=inference_mode,
            use_se=False,
            num_conv_branches=1,
        ),
        MobileOneBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            groups=out_channels,
            inference_mode=inference_mode,
            use_se=False,
            num_conv_branches=1,
        ),
        MobileOneBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            inference_mode=inference_mode,
            use_se=False,
            num_conv_branches=1,
        ),
    )


class MHSA(nn.Layer):
    def __init__(
        self,
        dim,
        head_dim=32,
        qkv_bias=False,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias_attr=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        x = x.flatten(2).transpose([0, 2, 1])
        qkv = (
            self.qkv(x)
            .reshape([B, N, 3, self.num_heads, self.head_dim])
            .transpose([2, 0, 3, 1, 4])
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose([0, 1, 3, 2])
        attn = F.softmax(attn, axis=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose([0, 2, 1, 3]).reshape([B, N, C])
        x = self.proj_drop(self.proj(x))
        return x.transpose([0, 2, 1]).reshape([B, C, H, W])


class PatchEmbed(nn.Layer):
    def __init__(
        self,
        patch_size,
        stride,
        in_channels,
        embed_dim,
        inference_mode=False,
        use_se=False,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            ReparamLargeKernelConv(
                in_channels=in_channels,
                out_channels=embed_dim,
                kernel_size=patch_size,
                stride=stride,
                groups=in_channels,
                small_kernel=3,
                inference_mode=inference_mode,
                use_se=use_se,
            ),
            MobileOneBlock(
                in_channels=embed_dim,
                out_channels=embed_dim,
                kernel_size=1,
                stride=1,
                padding=0,
                groups=1,
                inference_mode=inference_mode,
                use_se=False,
                num_conv_branches=1,
            ),
        )

    def forward(self, x):
        return self.proj(x)


class RepMixer(nn.Layer):
    def __init__(
        self,
        dim,
        kernel_size=3,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
        inference_mode=False,
    ):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.inference_mode = inference_mode
        if inference_mode:
            self.reparam_conv = nn.Conv2D(
                in_channels=dim,
                out_channels=dim,
                kernel_size=kernel_size,
                stride=1,
                padding=kernel_size // 2,
                groups=dim,
                bias_attr=True,
            )
        else:
            self.norm = MobileOneBlock(
                dim,
                dim,
                kernel_size,
                padding=kernel_size // 2,
                groups=dim,
                use_act=False,
                use_scale_branch=False,
                num_conv_branches=0,
            )
            self.mixer = MobileOneBlock(
                dim,
                dim,
                kernel_size,
                padding=kernel_size // 2,
                groups=dim,
                use_act=False,
            )
            self.use_layer_scale = use_layer_scale
            if use_layer_scale:
                self.layer_scale = self.create_parameter(
                    shape=[dim, 1, 1],
                    default_initializer=nn.initializer.Constant(
                        layer_scale_init_value
                    ),
                )

    def forward(self, x):
        if hasattr(self, "reparam_conv"):
            return self.reparam_conv(x)
        if self.use_layer_scale:
            return x + self.layer_scale * (self.mixer(x) - self.norm(x))
        return x + self.mixer(x) - self.norm(x)


class ConvFFN(nn.Layer):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        self.conv = nn.Sequential(
            (
                "conv",
                nn.Conv2D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=7,
                    padding=3,
                    groups=in_channels,
                    bias_attr=False,
                ),
            ),
            ("bn", nn.BatchNorm2D(num_features=out_channels)),
        )
        self.fc1 = nn.Conv2D(in_channels, hidden_channels, kernel_size=1)
        self.act = act_layer()
        self.fc2 = nn.Conv2D(hidden_channels, out_channels, kernel_size=1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.conv(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class RepCPE(nn.Layer):
    def __init__(
        self,
        in_channels,
        embed_dim=768,
        spatial_shape=(7, 7),
        inference_mode=False,
    ):
        super().__init__()
        if isinstance(spatial_shape, int):
            spatial_shape = (spatial_shape, spatial_shape)
        self.spatial_shape = spatial_shape
        self.embed_dim = embed_dim
        self.in_channels = in_channels
        self.groups = embed_dim
        if inference_mode:
            self.reparam_conv = nn.Conv2D(
                in_channels=in_channels,
                out_channels=embed_dim,
                kernel_size=spatial_shape,
                stride=1,
                padding=int(spatial_shape[0] // 2),
                groups=embed_dim,
                bias_attr=True,
            )
        else:
            self.pe = nn.Conv2D(
                in_channels,
                embed_dim,
                spatial_shape,
                1,
                int(spatial_shape[0] // 2),
                bias_attr=True,
                groups=embed_dim,
            )

    def forward(self, x):
        if hasattr(self, "reparam_conv"):
            return self.reparam_conv(x)
        return x + self.pe(x)


class RepMixerBlock(nn.Layer):
    def __init__(
        self,
        dim,
        kernel_size=3,
        mlp_ratio=4.0,
        act_layer=nn.GELU,
        drop=0.0,
        drop_path=0.0,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
        inference_mode=False,
    ):
        super().__init__()
        self.token_mixer = RepMixer(
            dim,
            kernel_size=kernel_size,
            use_layer_scale=use_layer_scale,
            layer_scale_init_value=layer_scale_init_value,
            inference_mode=inference_mode,
        )
        self.convffn = ConvFFN(
            in_channels=dim,
            hidden_channels=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.drop_path = nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = self.create_parameter(
                shape=[dim, 1, 1],
                default_initializer=nn.initializer.Constant(layer_scale_init_value),
            )

    def forward(self, x):
        x = self.token_mixer(x)
        if self.use_layer_scale:
            return x + self.drop_path(self.layer_scale * self.convffn(x))
        return x + self.drop_path(self.convffn(x))


class AttentionBlock(nn.Layer):
    def __init__(
        self,
        dim,
        mlp_ratio=4.0,
        act_layer=nn.GELU,
        norm_layer=nn.BatchNorm2D,
        drop=0.0,
        drop_path=0.0,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
    ):
        super().__init__()
        self.norm = norm_layer(dim)
        self.token_mixer = MHSA(dim=dim)
        self.convffn = ConvFFN(
            in_channels=dim,
            hidden_channels=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.drop_path = nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale_1 = self.create_parameter(
                shape=[dim, 1, 1],
                default_initializer=nn.initializer.Constant(layer_scale_init_value),
            )
            self.layer_scale_2 = self.create_parameter(
                shape=[dim, 1, 1],
                default_initializer=nn.initializer.Constant(layer_scale_init_value),
            )

    def forward(self, x):
        if self.use_layer_scale:
            x = x + self.drop_path(
                self.layer_scale_1 * self.token_mixer(self.norm(x))
            )
            return x + self.drop_path(self.layer_scale_2 * self.convffn(x))
        x = x + self.drop_path(self.token_mixer(self.norm(x)))
        return x + self.drop_path(self.convffn(x))


class FastViT(nn.Layer):
    def __init__(
        self,
        layers,
        token_mixers,
        embed_dims=None,
        mlp_ratios=None,
        downsamples=None,
        se_downsamples=None,
        repmixer_kernel_size=3,
        norm_layer=nn.BatchNorm2D,
        act_layer=nn.GELU,
        num_classes=1000,
        pos_embs=None,
        down_patch_size=7,
        down_stride=2,
        drop_rate=0.0,
        drop_path_rate=0.0,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
        cls_ratio=2.0,
        inference_mode=False,
        **kwargs,
    ):
        super().__init__()
        if pos_embs is None:
            pos_embs = [None] * len(layers)
        if se_downsamples is None:
            se_downsamples = [False] * len(layers)
        self.patch_embed = convolutional_stem(3, embed_dims[0], inference_mode)
        network = []
        for i in range(len(layers)):
            if pos_embs[i] is not None:
                network.append(
                    pos_embs[i](
                        embed_dims[i], embed_dims[i], inference_mode=inference_mode
                    )
                )
            stage = nn.LayerList()
            for _ in range(layers[i]):
                if token_mixers[i] == "repmixer":
                    stage.append(
                        RepMixerBlock(
                            embed_dims[i],
                            kernel_size=repmixer_kernel_size,
                            mlp_ratio=mlp_ratios[i],
                            act_layer=act_layer,
                            inference_mode=inference_mode,
                        )
                    )
                else:
                    stage.append(
                        AttentionBlock(
                            embed_dims[i],
                            mlp_ratio=mlp_ratios[i],
                            act_layer=act_layer,
                            norm_layer=norm_layer,
                        )
                    )
            network.append(stage)
            if i < len(layers) - 1:
                if downsamples[i] or embed_dims[i] != embed_dims[i + 1]:
                    network.append(
                        PatchEmbed(
                            patch_size=down_patch_size,
                            stride=down_stride,
                            in_channels=embed_dims[i],
                            embed_dim=embed_dims[i + 1],
                            inference_mode=inference_mode,
                            use_se=se_downsamples[i + 1],
                        )
                    )
        self.network = nn.LayerList(network)
        self.conv_exp = MobileOneBlock(
            in_channels=embed_dims[-1],
            out_channels=int(embed_dims[-1] * cls_ratio),
            kernel_size=3,
            stride=1,
            padding=1,
            groups=embed_dims[-1],
            inference_mode=inference_mode,
            use_se=True,
            num_conv_branches=1,
        )
        self.head = (
            nn.Linear(int(embed_dims[-1] * cls_ratio), num_classes)
            if num_classes > 0
            else nn.Identity()
        )

    def forward(self, x):
        x = self.patch_embed(x)
        for block in self.network:
            if isinstance(block, nn.LayerList):
                for sub_block in block:
                    x = sub_block(x)
            else:
                x = block(x)
        x = self.conv_exp(x)
        if isinstance(self.head, nn.Linear):
            x = x.mean(axis=[2, 3])
        return self.head(x)


def mci0(**kwargs):
    return FastViT(
        layers=[2, 6, 10, 2],
        token_mixers=("repmixer", "repmixer", "repmixer", "attention"),
        embed_dims=[64, 128, 256, 512],
        mlp_ratios=[3, 3, 3, 3],
        downsamples=[True, True, True, True],
        se_downsamples=[False, False, True, True],
        pos_embs=[None, None, None, partial(RepCPE, spatial_shape=(7, 7))],
        **kwargs,
    )


class LayerNormChannel(nn.Layer):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.weight = self.create_parameter(
            shape=[num_features], default_initializer=nn.initializer.Constant(1.0)
        )
        self.bias = self.create_parameter(
            shape=[num_features], default_initializer=nn.initializer.Constant(0.0)
        )
        self.eps = eps

    def forward(self, x):
        mean = x.mean(axis=1, keepdim=True)
        variance = (x - mean).square().mean(axis=1, keepdim=True)
        x = (x - mean) * paddle.rsqrt(variance + self.eps)
        return self.weight.reshape([1, -1, 1, 1]) * x + self.bias.reshape([1, -1, 1, 1])


def mci3(projection_dim=None, **kwargs):
    return FastViTStages(
        layers=(2, 12, 24, 4, 2),
        embed_dims=(96, 192, 384, 768, 1536),
        mlp_ratios=(4, 4, 4, 4, 4),
        downsamples=(False, True, True, True, True),
        se_downsamples=(False, False, False, False, False),
        pos_embs=(
            None, None, None,
            partial(RepConditionalPosEnc, spatial_shape=(7, 7)),
            partial(RepConditionalPosEnc, spatial_shape=(7, 7)),
        ),
        token_mixers=("repmixer", "repmixer", "repmixer", "attention", "attention"),
        lkc_use_act=True,
        stem_use_scale_branch=False,
        norm_layer=LayerNormChannel,
        **kwargs,
    )


def mci4(projection_dim=None, **kwargs):
    return FastViTStages(
        layers=(2, 12, 24, 4, 4),
        embed_dims=(128, 256, 512, 1024, 2048),
        mlp_ratios=(4, 4, 4, 4, 4),
        downsamples=(False, True, True, True, True),
        se_downsamples=(False, False, False, False, False),
        pos_embs=(
            None, None, None,
            partial(RepConditionalPosEnc, spatial_shape=(7, 7)),
            partial(RepConditionalPosEnc, spatial_shape=(7, 7)),
        ),
        token_mixers=("repmixer", "repmixer", "repmixer", "attention", "attention"),
        lkc_use_act=True,
        stem_use_scale_branch=False,
        norm_layer=LayerNormChannel,
        **kwargs,
    )


def mci2(**kwargs):
    return FastViT(
        layers=[4, 12, 24, 4],
        token_mixers=("repmixer", "repmixer", "repmixer", "attention"),
        embed_dims=[80, 160, 320, 640],
        mlp_ratios=[3, 3, 3, 3],
        downsamples=[True, True, True, True],
        se_downsamples=[False, False, True, True],
        pos_embs=[None, None, None, partial(RepCPE, spatial_shape=(7, 7))],
        **kwargs,
    )


class LayerNormFP32(nn.LayerNorm):
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__(
            normalized_shape=normalized_shape,
            epsilon=eps,
            weight_attr=None if elementwise_affine else False,
            bias_attr=None if elementwise_affine else False,
        )

    def forward(self, x):
        return super().forward(x.astype("float32")).astype(x.dtype)


def get_normalization_layer(norm_type, num_features):
    if norm_type == "layer_norm":
        return nn.LayerNorm(num_features)
    if norm_type == "layer_norm_fp32":
        return LayerNormFP32(num_features)
    raise NotImplementedError(f"Option: {norm_type} not supported.")


class PositionalEmbedding(nn.Layer):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        padding_idx=None,
        is_learnable=False,
        interpolation_mode="bilinear",
    ):
        super().__init__()
        self.pos_embed = LearnablePositionalEmbedding(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
            interpolation_mode=interpolation_mode,
        )

    def forward(self, seq_len, *args, **kwargs):
        return self.pos_embed(seq_len, *args, **kwargs)


class LearnablePositionalEmbedding(nn.Layer):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        padding_idx=None,
        interpolation_mode="bilinear",
    ):
        super().__init__()
        self.pos_embed = self.create_parameter(
            shape=[1, 1, num_embeddings, embedding_dim],
            default_initializer=nn.initializer.TruncatedNormal(
                std=embedding_dim**-0.5
            ),
        )
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.padding_idx = padding_idx
        self.interpolation_mode = interpolation_mode

    def forward(self, seq_len, *args, **kwargs):
        pos_embed = self.pos_embed
        if self.padding_idx is not None:
            with paddle.no_grad():
                pos_embed[:, :, self.padding_idx, ...] = 0.0
        if seq_len != self.num_embeddings:
            pos_embed = F.interpolate(
                pos_embed,
                size=(seq_len, self.embedding_dim),
                mode=self.interpolation_mode,
            )
        return pos_embed.reshape([1, seq_len, self.embedding_dim])


class MultiHeadAttention(nn.Layer):
    def __init__(
        self,
        embed_dim,
        num_heads,
        attn_dropout=0.0,
        bias=True,
        output_dim=None,
    ):
        if output_dim is None:
            output_dim = embed_dim
        super().__init__()
        self.qkv_proj = nn.Linear(
            in_features=embed_dim, out_features=3 * embed_dim, bias_attr=bias
        )
        self.attn_dropout = nn.Dropout(p=attn_dropout)
        self.out_proj = nn.Linear(
            in_features=embed_dim, out_features=output_dim, bias_attr=bias
        )
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.num_heads = num_heads
        self.embed_dim = embed_dim

    def forward(self, x_q, attn_mask=None):
        b_sz, S_len, _ = x_q.shape
        qkv = self.qkv_proj(x_q).reshape([b_sz, S_len, 3, self.num_heads, -1])
        qkv = qkv.transpose([0, 3, 2, 1, 4])
        query, key, value = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        query = query * self.scaling
        attn = paddle.matmul(query, key.transpose([0, 1, 3, 2]))
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = self.attn_dropout(F.softmax(attn, axis=-1))
        out = paddle.matmul(attn, value)
        out = out.transpose([0, 2, 1, 3]).reshape([b_sz, S_len, -1])
        return self.out_proj(out)


class TransformerEncoder(nn.Layer):
    def __init__(
        self,
        embed_dim,
        num_heads,
        ffn_latent_dim,
        transformer_norm_layer="layer_norm",
        dropout=0.0,
    ):
        super().__init__()
        self.pre_norm_mha = nn.Sequential(
            get_normalization_layer(transformer_norm_layer, embed_dim),
            MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads),
        )
        self.pre_norm_ffn = nn.Sequential(
            get_normalization_layer(transformer_norm_layer, embed_dim),
            nn.Linear(embed_dim, ffn_latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_latent_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, attn_mask=None):
        x = x + self.pre_norm_mha[1](self.pre_norm_mha[0](x), attn_mask=attn_mask)
        return x + self.pre_norm_ffn(x)


class GlobalPool2D(nn.Layer):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = self.create_parameter(
            shape=[in_dim, out_dim],
            default_initializer=nn.initializer.Normal(std=in_dim**-0.5),
        )

    def forward(self, x):
        return paddle.matmul(x.mean(axis=[2, 3]), self.proj)


class SimpleImageProjectionHead(nn.Layer):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = self.create_parameter(
            shape=[in_dim, out_dim],
            default_initializer=nn.initializer.Normal(std=in_dim**-0.5),
        )

    def forward(self, x):
        return paddle.matmul(x, self.proj)


class ConvNormAct(nn.Layer):
    def __init__(
        self,
        cfg,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        dilation=1,
        padding=None,
        groups=1,
        bias=False,
        use_norm=True,
        use_act=True,
        norm_layer=None,
        act_layer=None,
    ):
        super().__init__()
        self.ndim = 2
        if norm_layer is None and use_norm:
            norm_type = cfg.get("normalization", "batch_norm")
            if norm_type == "batch_norm":
                norm_layer = nn.BatchNorm2D(
                    num_features=out_channels,
                    momentum=1.0 - cfg.get("momentum", 0.1),
                )
            else:
                norm_layer = get_normalization_layer(norm_type, out_channels)
        if act_layer is None and use_act:
            act_layer = nn.GELU()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size,) * self.ndim
        if isinstance(stride, int):
            stride = (stride,) * self.ndim
        if isinstance(dilation, int):
            dilation = (dilation,) * self.ndim
        if padding is None:
            padding = [int((k - 1) / 2 * d) for k, d in zip(kernel_size, dilation)]
        self.block = nn.Sequential()
        self.block.add_sublayer(
            "conv",
            nn.Conv2D(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias_attr=bias,
            ),
        )
        if use_norm:
            self.block.add_sublayer("norm", norm_layer)
        if use_act:
            self.block.add_sublayer("act", act_layer)

    def forward(self, x):
        return self.block(x)


class VisionTransformer(nn.Layer):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__()
        self.projection_dim = kwargs.get("projection_dim", None)
        num_classes = cfg.get("n_classes", 1000)
        kernel_sizes_conv_stem = [4, 2, 2]
        strides_conv_stem = [4, 2, 2]
        num_embeddings = (224 // 16) ** 2
        embed_dim = cfg["embed_dim"]
        self.embed_dim = embed_dim
        n_transformer_layers = cfg["n_transformer_layers"]
        num_heads = cfg["n_attn_heads"]
        norm_layer = cfg.get("norm_layer", "layer_norm")
        conv_stem_proj_dim = max(32, embed_dim // 4)
        self.patch_emb = nn.Sequential(
            ConvNormAct(
                cfg,
                3,
                conv_stem_proj_dim,
                kernel_sizes_conv_stem[0],
                strides_conv_stem[0],
                bias=False,
                use_norm=True,
                use_act=True,
            ),
            ConvNormAct(
                cfg,
                conv_stem_proj_dim,
                conv_stem_proj_dim,
                kernel_sizes_conv_stem[1],
                strides_conv_stem[1],
                bias=False,
                use_norm=True,
                use_act=True,
            ),
            ConvNormAct(
                cfg,
                conv_stem_proj_dim,
                embed_dim,
                kernel_sizes_conv_stem[2],
                strides_conv_stem[2],
                bias=True,
                use_norm=False,
                use_act=False,
            ),
        )
        use_cls_token = not cfg.get("no_cls_token", False)
        self.transformer = nn.LayerList(
            [
                TransformerEncoder(
                    embed_dim=embed_dim,
                    ffn_latent_dim=embed_dim * 4,
                    num_heads=num_heads,
                    transformer_norm_layer=norm_layer,
                )
                for _ in range(n_transformer_layers)
            ]
        )
        self.post_transformer_norm = get_normalization_layer(norm_layer, embed_dim)
        if self.projection_dim is None:
            self.classifier = nn.Linear(embed_dim, num_classes)
        else:
            self.classifier = SimpleImageProjectionHead(embed_dim, self.projection_dim)
        if use_cls_token:
            self.cls_token = self.create_parameter(
                shape=[1, 1, embed_dim],
                default_initializer=nn.initializer.TruncatedNormal(std=0.02),
            )
        else:
            self.cls_token = None
        self.pos_embed = PositionalEmbedding(
            num_embeddings=num_embeddings, embedding_dim=embed_dim
        )
        self.emb_dropout = nn.Dropout(p=cfg.get("pos_emb_drop_p", 0.0))

    def forward(self, x):
        x = self.patch_emb(x)
        x = x.flatten(2).transpose([0, 2, 1])
        x = x + self.pos_embed(x.shape[1]).astype(x.dtype)
        if self.cls_token is not None:
            x = paddle.concat(
                (self.cls_token.expand([x.shape[0], -1, -1]), x), axis=1
            )
        x = self.emb_dropout(x)
        for layer in self.transformer:
            x = layer(x)
        x = self.post_transformer_norm(x)
        if self.cls_token is not None:
            x = x[:, 0]
        else:
            x = x.mean(axis=1)
        return self.classifier(x)


def vit_b16(**kwargs):
    cfg = {
        "norm_layer": "layer_norm_fp32",
        "embed_dim": 768,
        "n_transformer_layers": 12,
        "n_attn_heads": 12,
    }
    return VisionTransformer(cfg, **kwargs)


class CLIPImageTransformer(CLIPVisionTransformer):
    def __init__(self, projection_dim=768, **kwargs):
        super().__init__(
            model_name="CLIP_vit_large_patch14_224",
            img_size=224,
            patch_size=14,
            embed_dim=1024,
            depth=24,
            num_heads=16,
            output_dim=projection_dim,
            qkv_bias=True,
            conv_bias=False,
            return_embed=True,
            head_init_scale=1,
            **kwargs,
        )
        del self.proj
        self.proj = None
        self.head = nn.Linear(self.embed_dim, projection_dim)
        norm_pre = self.ln_pre
        del self.ln_pre
        self.norm_pre = norm_pre

    def forward_features(self, x):
        x, spatial_shape = self.patch_embed(x)
        cls_token = self.cls_token.expand([x.shape[0], -1, -1])
        x = paddle.concat([cls_token, x], axis=1)
        x = x + resize_pos_embed(self.pos_embed, self.window_size, spatial_shape)
        x = self.pos_drop(self.norm_pre(x))
        for block in self.blocks:
            x = block(x)
        return self.norm(x[:, 0])


def vit_l14(**kwargs):
    return CLIPImageTransformer(**kwargs)


class TextTransformer(nn.Layer):
    def __init__(self, cfg, projection_dim):
        super().__init__()
        model_dim = cfg["dim"]
        no_pos_embedding = cfg.get("no_pos_embedding", False)
        embed_dropout = cfg.get("embed_dropout", 0.0)
        norm_layer = cfg["norm_layer"]
        self.vocab_size = cfg["vocab_size"]
        self.projection_dim = projection_dim
        self.embedding_layer = nn.Embedding(
            num_embeddings=self.vocab_size, embedding_dim=model_dim
        )
        context_length = cfg["context_length"]
        assert context_length is not None
        self.positional_embedding = (
            None
            if no_pos_embedding
            else PositionalEmbedding(
                num_embeddings=context_length, embedding_dim=model_dim
            )
        )
        self.embedding_dropout = nn.Dropout(p=embed_dropout)
        n_transformer_layers = cfg["n_transformer_layers"]
        ffn_multipliers = cfg["ffn_multiplier_per_layer"]
        if isinstance(ffn_multipliers, (float, int)):
            ffn_multipliers = [ffn_multipliers] * n_transformer_layers
        ffn_dims = [
            int(math.ceil(model_dim * ffn_mult / 16.0) * 16.0)
            for ffn_mult in ffn_multipliers
        ]
        mha_heads = cfg["n_heads_per_layer"]
        if isinstance(mha_heads, int):
            mha_heads = [mha_heads] * n_transformer_layers
        self.transformer = nn.LayerList(
            [
                TransformerEncoder(
                    embed_dim=model_dim,
                    num_heads=mha_heads[layer_idx],
                    ffn_latent_dim=ffn_dims[layer_idx],
                    transformer_norm_layer=norm_layer,
                )
                for layer_idx in range(n_transformer_layers)
            ]
        )
        self.final_layer_norm = get_normalization_layer(norm_layer, model_dim)
        self.projection_layer = self.create_parameter(
            shape=[model_dim, self.projection_dim],
            default_initializer=nn.initializer.XavierUniform(),
        )
        self.causal_masking = cfg["causal_masking"]

    def forward_embedding(self, text_tokens):
        token_emb = self.embedding_layer(text_tokens)
        seq_len = token_emb.shape[1]
        if self.positional_embedding is not None:
            token_emb = token_emb + self.positional_embedding(seq_len).astype(
                token_emb.dtype
            )
        return self.embedding_dropout(token_emb)

    def build_attention_mask(self, context_length):
        mask = paddle.full([context_length, context_length], float("-inf"))
        return paddle.triu(mask, diagonal=1)

    def encode_text(self, text_tokens, return_all_tokens=False):
        token_emb = self.forward_embedding(text_tokens)
        attn_mask = None
        if self.causal_masking:
            attn_mask = self.build_attention_mask(
                context_length=text_tokens.shape[1],
            ).astype(token_emb.dtype)
        for layer in self.transformer:
            token_emb = layer(token_emb, attn_mask=attn_mask)
        token_emb = self.final_layer_norm(token_emb)
        if return_all_tokens:
            return token_emb
        eot_indices = text_tokens.argmax(axis=-1)
        indices = paddle.stack(
            [paddle.arange(paddle.shape(text_tokens)[0], dtype="int64"), eot_indices],
            axis=1,
        )
        token_emb = paddle.gather_nd(token_emb, indices)
        return paddle.matmul(token_emb, self.projection_layer)

    def forward(self, text_tokens, return_all_tokens=False):
        return self.encode_text(text_tokens, return_all_tokens=return_all_tokens)


class PooledLinearHead(nn.Layer):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.fc(x.mean(axis=[2, 3]))


class MCi(nn.Layer):
    def __init__(self, model_name, projection_dim=None):
        super().__init__()
        self.projection_dim = projection_dim
        if model_name == "mci0":
            self.model = mci0(projection_dim=projection_dim)
        elif model_name == "mci2":
            self.model = mci2(projection_dim=projection_dim)
        elif model_name == "mci3":
            self.model = mci3(projection_dim=projection_dim)
        elif model_name == "mci4":
            self.model = mci4(projection_dim=projection_dim)
        elif model_name == "vit_b16":
            self.model = vit_b16(projection_dim=projection_dim)
        elif model_name == "vit_l14":
            self.model = vit_l14(projection_dim=projection_dim)
        else:
            raise ValueError(f"Unsupported model name: {model_name}")
        if projection_dim is not None and model_name in ("mci3", "mci4"):
            self.model.head = PooledLinearHead(
                self._get_in_feature_dimension(self.model.head), projection_dim
            )
        elif projection_dim is not None and model_name not in ("vit_b16", "vit_l14"):
            self.model.head = GlobalPool2D(
                in_dim=self._get_in_feature_dimension(self.model.head),
                out_dim=projection_dim,
            )

    def forward(self, x, *args, **kwargs):
        return self.model(x)

    @staticmethod
    def _get_in_feature_dimension(image_classifier):
        if isinstance(image_classifier, nn.Sequential):
            for layer in image_classifier:
                if isinstance(layer, nn.Linear):
                    return layer.weight.shape[0]
        elif isinstance(image_classifier, nn.Linear):
            return image_classifier.weight.shape[0]
        raise NotImplementedError(
            f"Cannot get input feature dimension of {image_classifier}."
        )


class CLIP(nn.Layer):
    @classmethod
    def from_variant(cls, variant_name, **kwargs):
        variant_name = variant_name.lower()
        if variant_name not in _MODEL_CONFIGS:
            raise ValueError(
                f"Unknown variant name: {variant_name}. "
                f"Available: {list(_MODEL_CONFIGS.keys())}"
            )
        return cls(cfg=_MODEL_CONFIGS[variant_name], **kwargs)

    def __init__(self, cfg, output_dict=False, class_num=None):
        super().__init__()
        self.output_dict = output_dict
        self.projection_dim = cfg["embed_dim"]
        self.classifier = (
            nn.Linear(self.projection_dim, class_num)
            if class_num is not None and class_num > 0 else nn.Identity()
        )
        self.image_encoder = MCi(
            model_name=cfg["image_cfg"]["model_name"],
            projection_dim=self.projection_dim,
        )
        self.text_encoder = TextTransformer(
            cfg=cfg["text_cfg"], projection_dim=self.projection_dim
        )
        self.logit_scale = self.create_parameter(
            shape=[],
            default_initializer=nn.initializer.Constant(math.log(1.0 / 0.07)),
        )

    def _exponentiate_and_clip_logits(self, max_scale=100.0):
        scale = paddle.exp(self.logit_scale)
        return paddle.clip(scale, 0, max_scale)

    def encode_image(self, image, normalize=False):
        image_encoder_out = self.image_encoder(image)
        if isinstance(image_encoder_out, dict):
            features = image_encoder_out["logits"]
        else:
            features = image_encoder_out
        return F.normalize(features, axis=-1) if normalize else features

    def encode_text(self, text, normalize=False):
        text_features = self.text_encoder(text_tokens=text)
        return F.normalize(text_features, axis=-1) if normalize else text_features

    def forward(self, image=None, text=None):
        if text is None and image is not None and not self.output_dict:
            return self.classifier(self.encode_image(image))
        image_embeddings = (
            self.encode_image(image, normalize=True) if image is not None else None
        )
        text_embeddings = (
            self.encode_text(text, normalize=True) if text is not None else None
        )
        if self.output_dict:
            return {
                "image_features": image_embeddings,
                "text_features": text_embeddings,
                "logit_scale": self._exponentiate_and_clip_logits(),
            }
        return image_embeddings, text_embeddings, self._exponentiate_and_clip_logits()


_MODEL_CONFIGS = {
    "mobileclip2_s0": {
        "embed_dim": 512,
        "image_cfg": {"model_name": "mci0"},
        "text_cfg": {
            "context_length": 77,
            "vocab_size": 49408,
            "dim": 512,
            "n_heads_per_layer": 8,
            "n_transformer_layers": 12,
            "ffn_multiplier_per_layer": 4.0,
            "norm_layer": "layer_norm_fp32",
            "causal_masking": False,
        },
    },
    "mobileclip2_s2": {
        "embed_dim": 512,
        "image_cfg": {"model_name": "mci2"},
        "text_cfg": {
            "context_length": 77,
            "vocab_size": 49408,
            "dim": 512,
            "n_heads_per_layer": 8,
            "n_transformer_layers": 12,
            "ffn_multiplier_per_layer": 4.0,
            "norm_layer": "layer_norm_fp32",
            "causal_masking": False,
        },
    },
    "mobileclip2_s3": {
        "embed_dim": 768,
        "image_cfg": {"model_name": "mci3"},
        "text_cfg": {
            "context_length": 77,
            "vocab_size": 49408,
            "dim": 768,
            "n_heads_per_layer": 12,
            "n_transformer_layers": 12,
            "ffn_multiplier_per_layer": 4.0,
            "norm_layer": "layer_norm_fp32",
            "causal_masking": False,
        },
    },
    "mobileclip2_s4": {
        "embed_dim": 768,
        "image_cfg": {"model_name": "mci4"},
        "text_cfg": {
            "context_length": 77,
            "vocab_size": 49408,
            "dim": 768,
            "n_heads_per_layer": 12,
            "n_transformer_layers": 12,
            "ffn_multiplier_per_layer": 4.0,
            "norm_layer": "layer_norm_fp32",
            "causal_masking": False,
        },
    },
    "mobileclip2_b": {
        "embed_dim": 512,
        "image_cfg": {"model_name": "vit_b16"},
        "text_cfg": {
            "context_length": 77,
            "vocab_size": 49408,
            "dim": 512,
            "n_heads_per_layer": 8,
            "n_transformer_layers": 12,
            "ffn_multiplier_per_layer": 4.0,
            "norm_layer": "layer_norm_fp32",
            "causal_masking": True,
        },
    },
    "mobileclip2_l14": {
        "embed_dim": 768,
        "image_cfg": {"model_name": "vit_l14"},
        "text_cfg": {
            "context_length": 77,
            "vocab_size": 49408,
            "dim": 768,
            "n_heads_per_layer": 12,
            "n_transformer_layers": 12,
            "ffn_multiplier_per_layer": 4.0,
            "norm_layer": "layer_norm_fp32",
            "causal_masking": False,
        },
    },
}


def _mobileclip(variant_name, pretrained=False, use_ssld=False, **kwargs):
    model = CLIP.from_variant(variant_name, **kwargs)
    _load_pretrained(
        pretrained, model, MODEL_URLS.get(variant_name), use_ssld=use_ssld
    )
    return model


def MobileCLIP2_S0(pretrained=False, use_ssld=False, **kwargs):
    return _mobileclip("mobileclip2_s0", pretrained, use_ssld, **kwargs)


def MobileCLIP2_S2(pretrained=False, use_ssld=False, **kwargs):
    return _mobileclip("mobileclip2_s2", pretrained, use_ssld, **kwargs)


def MobileCLIP2_S3(pretrained=False, use_ssld=False, **kwargs):
    return _mobileclip("mobileclip2_s3", pretrained, use_ssld, **kwargs)


def MobileCLIP2_S4(pretrained=False, use_ssld=False, **kwargs):
    return _mobileclip("mobileclip2_s4", pretrained, use_ssld, **kwargs)


def MobileCLIP2_B(pretrained=False, use_ssld=False, **kwargs):
    return _mobileclip("mobileclip2_b", pretrained, use_ssld, **kwargs)


def MobileCLIP2_L14(pretrained=False, use_ssld=False, **kwargs):
    return _mobileclip("mobileclip2_l14", pretrained, use_ssld, **kwargs)

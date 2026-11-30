# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# reference: https://arxiv.org/abs/2207.10666
# Code was based on https://github.com/wkcn/TinyViT

import itertools

import paddle
import paddle.nn as nn
import paddle.nn.functional as F

from ....utils.save_load import load_dygraph_pretrain
from .vision_transformer import DropPath, ones_, trunc_normal_, zeros_

MODEL_URLS = {
    "TinyViT_5M": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/TinyViT_5M_pretrained.pdparams",
    "TinyViT_11M": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/TinyViT_11M_pretrained.pdparams",
    "TinyViT_21M": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/TinyViT_21M_pretrained.pdparams",
}

__all__ = list(MODEL_URLS.keys())


class Conv2d_BN(nn.Sequential):
    """Conv2D without bias followed by BatchNorm2D."""

    def __init__(
        self, a, b, ks=1, stride=1, pad=0, dilation=1, groups=1, bn_weight_init=1.0
    ):
        super().__init__()
        self.add_sublayer(
            "c",
            nn.Conv2D(
                a,
                b,
                ks,
                stride,
                pad,
                dilation=dilation,
                groups=groups,
                bias_attr=False,
            ),
        )
        self.add_sublayer(
            "bn",
            nn.BatchNorm2D(
                b,
                weight_attr=paddle.ParamAttr(
                    initializer=nn.initializer.Constant(bn_weight_init)
                ),
                bias_attr=paddle.ParamAttr(initializer=nn.initializer.Constant(0.0)),
            ),
        )


class PatchEmbed(nn.Layer):
    def __init__(self, in_chans, embed_dim, resolution, activation):
        super().__init__()
        self.patches_resolution = (resolution // 4, resolution // 4)
        n = embed_dim
        self.seq = nn.Sequential(
            Conv2d_BN(in_chans, n // 2, 3, 2, 1),
            activation(),
            Conv2d_BN(n // 2, n, 3, 2, 1),
        )

    def forward(self, x):
        return self.seq(x)


class MBConv(nn.Layer):
    def __init__(self, in_chans, out_chans, expand_ratio, activation, drop_path):
        super().__init__()
        hidden_chans = int(in_chans * expand_ratio)

        self.conv1 = Conv2d_BN(in_chans, hidden_chans, ks=1)
        self.act1 = activation()

        self.conv2 = Conv2d_BN(
            hidden_chans, hidden_chans, ks=3, stride=1, pad=1, groups=hidden_chans
        )
        self.act2 = activation()

        self.conv3 = Conv2d_BN(hidden_chans, out_chans, ks=1, bn_weight_init=0.0)
        self.act3 = activation()

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.conv1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.act2(x)
        x = self.conv3(x)
        x = self.drop_path(x)
        x = x + shortcut
        x = self.act3(x)
        return x


class PatchMerging(nn.Layer):
    def __init__(self, input_resolution, dim, out_dim, activation):
        super().__init__()
        self.input_resolution = input_resolution
        self.act = activation()
        self.conv1 = Conv2d_BN(dim, out_dim, 1, 1, 0)
        self.conv2 = Conv2d_BN(out_dim, out_dim, 3, 2, 1, groups=out_dim)
        self.conv3 = Conv2d_BN(out_dim, out_dim, 1, 1, 0)

    def forward(self, x):
        if x.ndim == 3:
            # [B, L, C] -> [B, C, H, W]
            H, W = self.input_resolution
            x = x.reshape([-1, H, W, x.shape[-1]]).transpose([0, 3, 1, 2])

        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.act(x)
        x = self.conv3(x)

        x = x.flatten(2).transpose([0, 2, 1])
        return x


class ConvLayer(nn.Layer):
    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        activation,
        drop_path=0.0,
        downsample=None,
        out_dim=None,
        conv_expand_ratio=4.0,
    ):
        super().__init__()
        self.blocks = nn.LayerList(
            [
                MBConv(
                    dim,
                    dim,
                    conv_expand_ratio,
                    activation,
                    drop_path[i] if isinstance(drop_path, list) else drop_path,
                )
                for i in range(depth)
            ]
        )

        if downsample is not None:
            self.downsample = downsample(
                input_resolution, dim=dim, out_dim=out_dim, activation=activation
            )
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class Mlp(nn.Layer):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.act = act_layer()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Layer):
    """Multi-head self-attention with learnable relative position biases (LeViT style)."""

    def __init__(self, dim, key_dim, num_heads=8, attn_ratio=4, resolution=(14, 14)):
        super().__init__()
        assert isinstance(resolution, tuple) and len(resolution) == 2
        self.num_heads = num_heads
        self.scale = key_dim**-0.5
        self.key_dim = key_dim
        nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        h = self.dh + nh_kd * 2

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, h)
        self.proj = nn.Linear(self.dh, dim)

        points = list(itertools.product(range(resolution[0]), range(resolution[1])))
        N = len(points)
        attention_offsets = {}
        idxs = []
        for p1 in points:
            for p2 in points:
                offset = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                if offset not in attention_offsets:
                    attention_offsets[offset] = len(attention_offsets)
                idxs.append(attention_offsets[offset])
        self.N = N
        self.attention_biases = self.create_parameter(
            shape=[num_heads, len(attention_offsets)],
            default_initializer=zeros_,
        )
        self.register_buffer(
            "attention_bias_idxs",
            paddle.to_tensor(idxs, dtype="int64"),
            persistable=False,
        )

    def forward(self, x):  # x: [B, N, C]
        N = x.shape[1]
        x = self.norm(x)

        qkv = self.qkv(x)
        # [B, N, num_heads, d]
        q, k, v = paddle.split(
            qkv.reshape([-1, N, self.num_heads, 2 * self.key_dim + self.d]),
            [self.key_dim, self.key_dim, self.d],
            axis=3,
        )
        # [B, num_heads, N, d]
        q = q.transpose([0, 2, 1, 3])
        k = k.transpose([0, 2, 1, 3])
        v = v.transpose([0, 2, 1, 3])

        # [num_heads, N, N], gathered every forward (no train/eval cache)
        attention_biases = paddle.gather(
            self.attention_biases, self.attention_bias_idxs, axis=1
        ).reshape([self.num_heads, self.N, self.N])
        attn = paddle.matmul(q, k, transpose_y=True) * self.scale + attention_biases
        attn = F.softmax(attn, axis=-1)
        x = paddle.matmul(attn, v).transpose([0, 2, 1, 3]).reshape([-1, N, self.dh])
        x = self.proj(x)
        return x


class TinyViTBlock(nn.Layer):
    """TinyViT block: window attention, depthwise local conv and MLP.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int, int]): Input resolution.
        num_heads (int): Number of attention heads.
        window_size (int): Window size. Default: 7
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.0
        drop (float): Dropout rate. Default: 0.0
        drop_path (float): Stochastic depth rate. Default: 0.0
        local_conv_size (int): Kernel size of the conv between attention and MLP. Default: 3
        activation (nn.Layer): Activation. Default: nn.GELU
    """

    def __init__(
        self,
        dim,
        input_resolution,
        num_heads,
        window_size=7,
        mlp_ratio=4.0,
        drop=0.0,
        drop_path=0.0,
        local_conv_size=3,
        activation=nn.GELU,
    ):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        assert window_size > 0, "window_size must be greater than 0"
        self.window_size = window_size

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        head_dim = dim // num_heads

        window_resolution = (window_size, window_size)
        self.attn = Attention(
            dim, head_dim, num_heads, attn_ratio=1, resolution=window_resolution
        )

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=activation,
            drop=drop,
        )

        pad = local_conv_size // 2
        self.local_conv = Conv2d_BN(
            dim, dim, ks=local_conv_size, stride=1, pad=pad, groups=dim
        )

    def forward(self, x):
        H, W = self.input_resolution
        C = self.dim
        L = H * W
        ws = self.window_size
        res_x = x
        if H == ws and W == ws:
            x = self.attn(x)
        else:
            x = x.reshape([-1, H, W, C])
            pad_b = (ws - H % ws) % ws
            pad_r = (ws - W % ws) % ws
            padding = pad_b > 0 or pad_r > 0
            if padding:
                x = F.pad(x, [0, pad_r, 0, pad_b], data_format="NHWC")

            pH, pW = H + pad_b, W + pad_r
            nH = pH // ws
            nW = pW // ws
            # window partition
            x = (
                x.reshape([-1, nH, ws, nW, ws, C])
                .transpose([0, 1, 3, 2, 4, 5])
                .reshape([-1, ws * ws, C])
            )
            x = self.attn(x)
            # window reverse
            x = (
                x.reshape([-1, nH, nW, ws, ws, C])
                .transpose([0, 1, 3, 2, 4, 5])
                .reshape([-1, pH, pW, C])
            )
            if padding:
                x = x[:, :H, :W]
            x = x.reshape([-1, L, C])

        x = res_x + self.drop_path(x)

        x = x.transpose([0, 2, 1]).reshape([-1, C, H, W])
        x = self.local_conv(x)
        x = x.reshape([-1, C, L]).transpose([0, 2, 1])

        x = x + self.drop_path(self.mlp(x))
        return x


class BasicLayer(nn.Layer):
    """A TinyViT stage of attention blocks followed by an optional PatchMerging."""

    def __init__(
        self,
        dim,
        input_resolution,
        depth,
        num_heads,
        window_size,
        mlp_ratio=4.0,
        drop=0.0,
        drop_path=0.0,
        downsample=None,
        local_conv_size=3,
        activation=nn.GELU,
        out_dim=None,
    ):
        super().__init__()
        self.blocks = nn.LayerList(
            [
                TinyViTBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    drop_path=(
                        drop_path[i] if isinstance(drop_path, list) else drop_path
                    ),
                    local_conv_size=local_conv_size,
                    activation=activation,
                )
                for i in range(depth)
            ]
        )

        if downsample is not None:
            self.downsample = downsample(
                input_resolution, dim=dim, out_dim=out_dim, activation=activation
            )
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class TinyViT(nn.Layer):
    """TinyViT.

    Args:
        img_size (int): Input image size. Default: 224
        in_chans (int): Number of input image channels. Default: 3
        class_num (int): Number of classes. Default: 1000
        embed_dims (list(int)): Embedding dims of the 4 stages.
        depths (list(int)): Number of blocks of the 4 stages.
        num_heads (list(int)): Number of attention heads of the 4 stages.
        window_sizes (list(int)): Window sizes of the 4 stages.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.0
        drop_rate (float): Dropout rate. Default: 0.0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        mbconv_expand_ratio (float): Expand ratio of MBConv in the first stage. Default: 4.0
        local_conv_size (int): Kernel size of the local conv in attention blocks. Default: 3
    """

    def __init__(
        self,
        img_size=224,
        in_chans=3,
        class_num=1000,
        embed_dims=[96, 192, 384, 768],
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_sizes=[7, 7, 14, 7],
        mlp_ratio=4.0,
        drop_rate=0.0,
        drop_path_rate=0.1,
        mbconv_expand_ratio=4.0,
        local_conv_size=3,
        **kwargs,
    ):
        super().__init__()
        self.class_num = class_num
        self.num_layers = len(depths)
        activation = nn.GELU

        self.patch_embed = PatchEmbed(
            in_chans=in_chans,
            embed_dim=embed_dims[0],
            resolution=img_size,
            activation=activation,
        )
        patches_resolution = self.patch_embed.patches_resolution

        # stochastic depth decay rule
        dpr = [x.item() for x in paddle.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.LayerList()
        for i_layer in range(self.num_layers):
            kwargs = dict(
                dim=embed_dims[i_layer],
                input_resolution=(
                    patches_resolution[0] // (2**i_layer),
                    patches_resolution[1] // (2**i_layer),
                ),
                depth=depths[i_layer],
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                downsample=(PatchMerging if i_layer < self.num_layers - 1 else None),
                out_dim=embed_dims[min(i_layer + 1, len(embed_dims) - 1)],
                activation=activation,
            )
            if i_layer == 0:
                layer = ConvLayer(conv_expand_ratio=mbconv_expand_ratio, **kwargs)
            else:
                layer = BasicLayer(
                    num_heads=num_heads[i_layer],
                    window_size=window_sizes[i_layer],
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    local_conv_size=local_conv_size,
                    **kwargs,
                )
            self.layers.append(layer)

        self.norm_head = nn.LayerNorm(embed_dims[-1])
        self.head = (
            nn.Linear(embed_dims[-1], class_num) if class_num > 0 else nn.Identity()
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight)
            if m.bias is not None:
                zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            zeros_(m.bias)
            ones_(m.weight)

    def forward_features(self, x):
        x = self.patch_embed(x)
        for layer in self.layers:
            x = layer(x)
        x = x.mean(1)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.norm_head(x)
        x = self.head(x)
        return x


def _load_pretrained(pretrained, model, model_url, use_ssld=False):
    if pretrained is False:
        pass
    elif pretrained is True:
        load_dygraph_pretrain(model, model_url, use_ssld=use_ssld)
    elif isinstance(pretrained, str):
        load_dygraph_pretrain(model, pretrained)
    else:
        raise RuntimeError(
            "pretrained type is not available. Please use `string` or `boolean` type."
        )


def TinyViT_5M(pretrained=False, use_ssld=False, **kwargs):
    model_kwargs = dict(
        embed_dims=[64, 128, 160, 320],
        depths=[2, 2, 6, 2],
        num_heads=[2, 4, 5, 10],
        window_sizes=[7, 7, 14, 7],
        drop_path_rate=0.0,
    )
    model_kwargs.update(kwargs)
    model = TinyViT(**model_kwargs)
    _load_pretrained(pretrained, model, MODEL_URLS["TinyViT_5M"], use_ssld=use_ssld)
    return model


def TinyViT_11M(pretrained=False, use_ssld=False, **kwargs):
    model_kwargs = dict(
        embed_dims=[64, 128, 256, 448],
        depths=[2, 2, 6, 2],
        num_heads=[2, 4, 8, 14],
        window_sizes=[7, 7, 14, 7],
        drop_path_rate=0.1,
    )
    model_kwargs.update(kwargs)
    model = TinyViT(**model_kwargs)
    _load_pretrained(pretrained, model, MODEL_URLS["TinyViT_11M"], use_ssld=use_ssld)
    return model


def TinyViT_21M(pretrained=False, use_ssld=False, **kwargs):
    model_kwargs = dict(
        embed_dims=[96, 192, 384, 576],
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 18],
        window_sizes=[7, 7, 14, 7],
        drop_path_rate=0.2,
    )
    model_kwargs.update(kwargs)
    model = TinyViT(**model_kwargs)
    _load_pretrained(pretrained, model, MODEL_URLS["TinyViT_21M"], use_ssld=use_ssld)
    return model

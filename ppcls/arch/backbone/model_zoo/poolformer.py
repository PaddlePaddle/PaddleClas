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

# reference: https://arxiv.org/abs/2111.11418
# Code was based on https://github.com/sail-sg/poolformer

import paddle.nn as nn

from ....utils.save_load import load_dygraph_pretrain
from .vision_transformer import DropPath, trunc_normal_, zeros_

MODEL_URLS = {
    "PoolFormer_s12": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PoolFormer_s12_pretrained.pdparams",
    "PoolFormer_s24": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PoolFormer_s24_pretrained.pdparams",
    "PoolFormer_s36": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PoolFormer_s36_pretrained.pdparams",
    "PoolFormer_m36": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PoolFormer_m36_pretrained.pdparams",
    "PoolFormer_m48": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PoolFormer_m48_pretrained.pdparams",
}

__all__ = list(MODEL_URLS.keys())


class PatchEmbed(nn.Layer):
    """Patch embedding implemented by a strided conv.

    Input: [B, C, H, W], output: [B, C', H / stride, W / stride]
    """

    def __init__(
        self,
        patch_size=16,
        stride=16,
        padding=0,
        in_chans=3,
        embed_dim=768,
        norm_layer=None,
    ):
        super().__init__()
        self.proj = nn.Conv2D(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=padding,
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


class GroupNorm(nn.GroupNorm):
    """Group normalization with 1 group. Input: [B, C, H, W]"""

    def __init__(self, num_channels, epsilon=1e-05):
        super().__init__(num_groups=1, num_channels=num_channels, epsilon=epsilon)


class Pooling(nn.Layer):
    """Pooling token mixer of PoolFormer."""

    def __init__(self, pool_size=3):
        super().__init__()
        # exclusive=True: padded positions are not counted in the average
        self.pool = nn.AvgPool2D(
            pool_size, stride=1, padding=pool_size // 2, exclusive=True
        )

    def forward(self, x):
        return self.pool(x) - x


class Mlp(nn.Layer):
    """MLP with 1x1 convolutions. Input: [B, C, H, W]"""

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
        self.fc1 = nn.Conv2D(in_features, hidden_features, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv2D(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2D):
            trunc_normal_(m.weight)
            if m.bias is not None:
                zeros_(m.bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PoolFormerBlock(nn.Layer):
    """One PoolFormer block.

    Args:
        dim (int): Embedding dim.
        pool_size (int): Pooling size. Default: 3
        mlp_ratio (float): MLP expansion ratio. Default: 4.0
        act_layer (nn.Layer): Activation. Default: nn.GELU
        norm_layer (nn.Layer): Normalization. Default: GroupNorm
        drop (float): Dropout rate. Default: 0.0
        drop_path (float): Stochastic depth rate. Default: 0.0
        use_layer_scale (bool): Whether to use LayerScale. Default: True
        layer_scale_init_value (float): Init value of LayerScale. Default: 1e-5
    """

    def __init__(
        self,
        dim,
        pool_size=3,
        mlp_ratio=4.0,
        act_layer=nn.GELU,
        norm_layer=GroupNorm,
        drop=0.0,
        drop_path=0.0,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.token_mixer = Pooling(pool_size=pool_size)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale_1 = self.create_parameter(
                shape=[dim],
                default_initializer=nn.initializer.Constant(layer_scale_init_value),
            )
            self.layer_scale_2 = self.create_parameter(
                shape=[dim],
                default_initializer=nn.initializer.Constant(layer_scale_init_value),
            )

    def forward(self, x):
        if self.use_layer_scale:
            x = x + self.drop_path(
                self.layer_scale_1.reshape([1, -1, 1, 1])
                * self.token_mixer(self.norm1(x))
            )
            x = x + self.drop_path(
                self.layer_scale_2.reshape([1, -1, 1, 1]) * self.mlp(self.norm2(x))
            )
        else:
            x = x + self.drop_path(self.token_mixer(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


def basic_blocks(
    dim,
    index,
    layers,
    pool_size=3,
    mlp_ratio=4.0,
    act_layer=nn.GELU,
    norm_layer=GroupNorm,
    drop_rate=0.0,
    drop_path_rate=0.0,
    use_layer_scale=True,
    layer_scale_init_value=1e-5,
):
    """Build the PoolFormer blocks of one stage."""
    blocks = []
    for block_idx in range(layers[index]):
        block_dpr = (
            drop_path_rate * (block_idx + sum(layers[:index])) / (sum(layers) - 1)
        )
        blocks.append(
            PoolFormerBlock(
                dim,
                pool_size=pool_size,
                mlp_ratio=mlp_ratio,
                act_layer=act_layer,
                norm_layer=norm_layer,
                drop=drop_rate,
                drop_path=block_dpr,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
            )
        )
    return nn.Sequential(*blocks)


class PoolFormer(nn.Layer):
    """PoolFormer.

    Args:
        layers (list(int)): Number of blocks of the 4 stages.
        embed_dims (list(int)): Embedding dims of the 4 stages.
        mlp_ratios (list(float)): MLP ratios of the 4 stages.
        downsamples (list(bool)): Whether to downsample between stages.
        pool_size (int): Pooling size. Default: 3
        norm_layer (nn.Layer): Normalization. Default: GroupNorm
        act_layer (nn.Layer): Activation. Default: nn.GELU
        class_num (int): Number of classes. Default: 1000
        in_patch_size, in_stride, in_pad (int): Stem patch embedding. Default: 7, 4, 2
        down_patch_size, down_stride, down_pad (int): Downsampling patch embedding. Default: 3, 2, 1
        drop_rate (float): Dropout rate. Default: 0.0
        drop_path_rate (float): Stochastic depth rate. Default: 0.0
        use_layer_scale (bool): Whether to use LayerScale. Default: True
        layer_scale_init_value (float): Init value of LayerScale. Default: 1e-5
    """

    def __init__(
        self,
        layers,
        embed_dims=None,
        mlp_ratios=None,
        downsamples=None,
        pool_size=3,
        norm_layer=GroupNorm,
        act_layer=nn.GELU,
        class_num=1000,
        in_patch_size=7,
        in_stride=4,
        in_pad=2,
        down_patch_size=3,
        down_stride=2,
        down_pad=1,
        drop_rate=0.0,
        drop_path_rate=0.0,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
        **kwargs,
    ):
        super().__init__()
        self.class_num = class_num

        self.patch_embed = PatchEmbed(
            patch_size=in_patch_size,
            stride=in_stride,
            padding=in_pad,
            in_chans=3,
            embed_dim=embed_dims[0],
        )

        # stages, with a downsampling patch embedding between two stages
        network = []
        for i in range(len(layers)):
            stage = basic_blocks(
                embed_dims[i],
                i,
                layers,
                pool_size=pool_size,
                mlp_ratio=mlp_ratios[i],
                act_layer=act_layer,
                norm_layer=norm_layer,
                drop_rate=drop_rate,
                drop_path_rate=drop_path_rate,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
            )
            network.append(stage)
            if i >= len(layers) - 1:
                break
            if downsamples[i] or embed_dims[i] != embed_dims[i + 1]:
                network.append(
                    PatchEmbed(
                        patch_size=down_patch_size,
                        stride=down_stride,
                        padding=down_pad,
                        in_chans=embed_dims[i],
                        embed_dim=embed_dims[i + 1],
                    )
                )
        self.network = nn.LayerList(network)

        self.norm = norm_layer(embed_dims[-1])
        self.head = (
            nn.Linear(embed_dims[-1], class_num) if class_num > 0 else nn.Identity()
        )

        self.apply(self.cls_init_weights)

    def cls_init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight)
            if m.bias is not None:
                zeros_(m.bias)

    def forward_features(self, x):
        x = self.patch_embed(x)
        for block in self.network:
            x = block(x)
        x = self.norm(x)
        return x.mean([-2, -1])

    def forward(self, x):
        x = self.forward_features(x)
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


def PoolFormer_s12(pretrained=False, use_ssld=False, **kwargs):
    model = PoolFormer(
        layers=[2, 2, 6, 2],
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[4, 4, 4, 4],
        downsamples=[True, True, True, True],
        **kwargs,
    )
    _load_pretrained(pretrained, model, MODEL_URLS["PoolFormer_s12"], use_ssld=use_ssld)
    return model


def PoolFormer_s24(pretrained=False, use_ssld=False, **kwargs):
    model = PoolFormer(
        layers=[4, 4, 12, 4],
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[4, 4, 4, 4],
        downsamples=[True, True, True, True],
        **kwargs,
    )
    _load_pretrained(pretrained, model, MODEL_URLS["PoolFormer_s24"], use_ssld=use_ssld)
    return model


def PoolFormer_s36(pretrained=False, use_ssld=False, **kwargs):
    model = PoolFormer(
        layers=[6, 6, 18, 6],
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[4, 4, 4, 4],
        downsamples=[True, True, True, True],
        layer_scale_init_value=1e-6,
        **kwargs,
    )
    _load_pretrained(pretrained, model, MODEL_URLS["PoolFormer_s36"], use_ssld=use_ssld)
    return model


def PoolFormer_m36(pretrained=False, use_ssld=False, **kwargs):
    model = PoolFormer(
        layers=[6, 6, 18, 6],
        embed_dims=[96, 192, 384, 768],
        mlp_ratios=[4, 4, 4, 4],
        downsamples=[True, True, True, True],
        layer_scale_init_value=1e-6,
        **kwargs,
    )
    _load_pretrained(pretrained, model, MODEL_URLS["PoolFormer_m36"], use_ssld=use_ssld)
    return model


def PoolFormer_m48(pretrained=False, use_ssld=False, **kwargs):
    model = PoolFormer(
        layers=[8, 8, 24, 8],
        embed_dims=[96, 192, 384, 768],
        mlp_ratios=[4, 4, 4, 4],
        downsamples=[True, True, True, True],
        layer_scale_init_value=1e-6,
        **kwargs,
    )
    _load_pretrained(pretrained, model, MODEL_URLS["PoolFormer_m48"], use_ssld=use_ssld)
    return model

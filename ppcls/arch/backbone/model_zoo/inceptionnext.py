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

# reference: https://arxiv.org/abs/2303.16900
# Code was based on https://github.com/sail-sg/inceptionnext

from functools import partial

import paddle
import paddle.nn as nn

from ....utils.save_load import load_dygraph_pretrain
from .vision_transformer import DropPath, trunc_normal_, zeros_

MODEL_URLS = {
    "InceptionNeXt_atto": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_atto_pretrained.pdparams",
    "InceptionNeXt_tiny": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_tiny_pretrained.pdparams",
    "InceptionNeXt_small": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_small_pretrained.pdparams",
    "InceptionNeXt_base": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_base_pretrained.pdparams",
    "InceptionNeXt_base_384": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/InceptionNeXt_base_384_pretrained.pdparams",
}

__all__ = list(MODEL_URLS.keys())


class InceptionDWConv2d(nn.Layer):
    """Inception depthwise convolution.

    The channels are split into four groups: identity, square kernel,
    horizontal band kernel and vertical band kernel.
    """

    def __init__(
        self, in_channels, square_kernel_size=3, band_kernel_size=11, branch_ratio=0.125
    ):
        super().__init__()
        gc = int(in_channels * branch_ratio)  # channels of each conv branch
        self.dwconv_hw = nn.Conv2D(
            gc, gc, square_kernel_size, padding=square_kernel_size // 2, groups=gc
        )
        self.dwconv_w = nn.Conv2D(
            gc,
            gc,
            kernel_size=(1, band_kernel_size),
            padding=(0, band_kernel_size // 2),
            groups=gc,
        )
        self.dwconv_h = nn.Conv2D(
            gc,
            gc,
            kernel_size=(band_kernel_size, 1),
            padding=(band_kernel_size // 2, 0),
            groups=gc,
        )
        self.split_indexes = [in_channels - 3 * gc, gc, gc, gc]

    def forward(self, x):
        x_id, x_hw, x_w, x_h = paddle.split(x, self.split_indexes, axis=1)
        return paddle.concat(
            [x_id, self.dwconv_hw(x_hw), self.dwconv_w(x_w), self.dwconv_h(x_h)], axis=1
        )


class ConvMlp(nn.Layer):
    """MLP using 1x1 convs that keeps spatial dims."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.ReLU,
        norm_layer=None,
        bias=True,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Conv2D(
            in_features,
            hidden_features,
            kernel_size=1,
            bias_attr=None if bias else False,
        )
        self.norm = norm_layer(hidden_features) if norm_layer else nn.Identity()
        self.act = act_layer()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Conv2D(
            hidden_features,
            out_features,
            kernel_size=1,
            bias_attr=None if bias else False,
        )

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class MlpHead(nn.Layer):
    """MLP classification head."""

    def __init__(
        self,
        dim,
        class_num=1000,
        mlp_ratio=3,
        act_layer=nn.GELU,
        norm_layer=partial(nn.LayerNorm, epsilon=1e-6),
        drop=0.0,
        bias=True,
    ):
        super().__init__()
        hidden_features = int(mlp_ratio * dim)
        bias_attr = None if bias else False
        self.fc1 = nn.Linear(dim, hidden_features, bias_attr=bias_attr)
        self.act = act_layer()
        self.norm = norm_layer(hidden_features)
        self.fc2 = nn.Linear(hidden_features, class_num, bias_attr=bias_attr)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x.mean([2, 3])  # global average pooling
        x = self.fc1(x)
        x = self.act(x)
        x = self.norm(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class MetaNeXtBlock(nn.Layer):
    """MetaNeXt block.

    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        ls_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """

    def __init__(
        self,
        dim,
        token_mixer=nn.Identity,
        norm_layer=nn.BatchNorm2D,
        mlp_layer=ConvMlp,
        mlp_ratio=4,
        act_layer=nn.GELU,
        ls_init_value=1e-6,
        drop_path=0.0,
    ):
        super().__init__()
        self.token_mixer = token_mixer(dim)
        self.norm = norm_layer(dim)
        self.mlp = mlp_layer(dim, int(mlp_ratio * dim), act_layer=act_layer)
        if ls_init_value:
            self.gamma = self.create_parameter(
                shape=[dim], default_initializer=nn.initializer.Constant(ls_init_value)
            )
        else:
            self.gamma = None
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.token_mixer(x)
        x = self.norm(x)
        x = self.mlp(x)
        if self.gamma is not None:
            x = x * self.gamma.reshape([1, -1, 1, 1])
        x = self.drop_path(x) + shortcut
        return x


class MetaNeXtStage(nn.Layer):
    def __init__(
        self,
        in_chs,
        out_chs,
        ds_stride=2,
        depth=2,
        drop_path_rates=None,
        ls_init_value=1.0,
        token_mixer=nn.Identity,
        act_layer=nn.GELU,
        norm_layer=None,
        mlp_ratio=4,
    ):
        super().__init__()
        if ds_stride > 1:
            self.downsample = nn.Sequential(
                norm_layer(in_chs),
                nn.Conv2D(in_chs, out_chs, kernel_size=ds_stride, stride=ds_stride),
            )
        else:
            self.downsample = nn.Identity()

        drop_path_rates = drop_path_rates or [0.0] * depth
        stage_blocks = []
        for i in range(depth):
            stage_blocks.append(
                MetaNeXtBlock(
                    dim=out_chs,
                    drop_path=drop_path_rates[i],
                    ls_init_value=ls_init_value,
                    token_mixer=token_mixer,
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                    mlp_ratio=mlp_ratio,
                )
            )
        self.blocks = nn.Sequential(*stage_blocks)

    def forward(self, x):
        x = self.downsample(x)
        x = self.blocks(x)
        return x


class MetaNeXt(nn.Layer):
    """MetaNeXt, the backbone of InceptionNeXt.

    Args:
        in_chans (int): Number of input image channels. Default: 3
        class_num (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: (3, 3, 9, 3)
        dims (tuple(int)): Feature dimension at each stage. Default: (96, 192, 384, 768)
        token_mixers: Token mixer function. Default: nn.Identity
        norm_layer: Normalization layer. Default: nn.BatchNorm2D
        act_layer: Activation function for MLP. Default: nn.GELU
        mlp_ratios (int or tuple(int)): MLP ratios. Default: (4, 4, 4, 3)
        head_fn: Classifier head. Default: MlpHead
        drop_rate (float): Head dropout rate. Default: 0.
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        ls_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """

    def __init__(
        self,
        in_chans=3,
        class_num=1000,
        depths=(3, 3, 9, 3),
        dims=(96, 192, 384, 768),
        token_mixers=nn.Identity,
        norm_layer=nn.BatchNorm2D,
        act_layer=nn.GELU,
        mlp_ratios=(4, 4, 4, 3),
        head_fn=MlpHead,
        drop_rate=0.0,
        drop_path_rate=0.0,
        ls_init_value=1e-6,
        **kwargs,
    ):
        super().__init__()

        num_stage = len(depths)
        if not isinstance(token_mixers, (list, tuple)):
            token_mixers = [token_mixers] * num_stage
        if not isinstance(mlp_ratios, (list, tuple)):
            mlp_ratios = [mlp_ratios] * num_stage

        self.class_num = class_num
        self.drop_rate = drop_rate
        self.stem = nn.Sequential(
            nn.Conv2D(in_chans, dims[0], kernel_size=4, stride=4), norm_layer(dims[0])
        )

        dpr = [x.item() for x in paddle.linspace(0, drop_path_rate, sum(depths))]
        stages = []
        prev_chs = dims[0]
        cur = 0
        # feature resolution stages, each consisting of multiple residual blocks
        for i in range(num_stage):
            out_chs = dims[i]
            stages.append(
                MetaNeXtStage(
                    prev_chs,
                    out_chs,
                    ds_stride=2 if i > 0 else 1,
                    depth=depths[i],
                    drop_path_rates=dpr[cur : cur + depths[i]],
                    ls_init_value=ls_init_value,
                    act_layer=act_layer,
                    token_mixer=token_mixers[i],
                    norm_layer=norm_layer,
                    mlp_ratio=mlp_ratios[i],
                )
            )
            prev_chs = out_chs
            cur += depths[i]
        self.stages = nn.Sequential(*stages)
        self.num_features = prev_chs
        self.head = head_fn(self.num_features, class_num, drop=drop_rate)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2D, nn.Linear)):
            trunc_normal_(m.weight)
            if m.bias is not None:
                zeros_(m.bias)

    def forward_features(self, x):
        x = self.stem(x)
        x = self.stages(x)
        return x

    def forward_head(self, x):
        x = self.head(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.forward_head(x)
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


def InceptionNeXt_atto(pretrained=False, use_ssld=False, **kwargs):
    model = MetaNeXt(
        depths=(2, 2, 6, 2),
        dims=(40, 80, 160, 320),
        token_mixers=partial(InceptionDWConv2d, band_kernel_size=9, branch_ratio=0.25),
        **kwargs,
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["InceptionNeXt_atto"], use_ssld=use_ssld
    )
    return model


def InceptionNeXt_tiny(pretrained=False, use_ssld=False, **kwargs):
    model = MetaNeXt(
        depths=(3, 3, 9, 3),
        dims=(96, 192, 384, 768),
        token_mixers=InceptionDWConv2d,
        **kwargs,
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["InceptionNeXt_tiny"], use_ssld=use_ssld
    )
    return model


def InceptionNeXt_small(pretrained=False, use_ssld=False, **kwargs):
    model = MetaNeXt(
        depths=(3, 3, 27, 3),
        dims=(96, 192, 384, 768),
        token_mixers=InceptionDWConv2d,
        **kwargs,
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["InceptionNeXt_small"], use_ssld=use_ssld
    )
    return model


def InceptionNeXt_base(pretrained=False, use_ssld=False, **kwargs):
    model = MetaNeXt(
        depths=(3, 3, 27, 3),
        dims=(128, 256, 512, 1024),
        token_mixers=InceptionDWConv2d,
        **kwargs,
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["InceptionNeXt_base"], use_ssld=use_ssld
    )
    return model


def InceptionNeXt_base_384(pretrained=False, use_ssld=False, **kwargs):
    model = MetaNeXt(
        depths=(3, 3, 27, 3),
        dims=(128, 256, 512, 1024),
        mlp_ratios=(4, 4, 4, 3),
        token_mixers=InceptionDWConv2d,
        **kwargs,
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["InceptionNeXt_base_384"], use_ssld=use_ssld
    )
    return model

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

# reference: https://arxiv.org/abs/2203.11926
# Code was based on https://github.com/microsoft/FocalNet

import paddle
import paddle.nn as nn

from ....utils.save_load import load_dygraph_pretrain
from .vision_transformer import DropPath, ones_, trunc_normal_, zeros_

MODEL_URLS = {
    "FocalNet_tiny_srf": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/FocalNet_tiny_srf_pretrained.pdparams",
    "FocalNet_tiny_lrf": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/FocalNet_tiny_lrf_pretrained.pdparams",
    "FocalNet_small_srf": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/FocalNet_small_srf_pretrained.pdparams",
    "FocalNet_small_lrf": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/FocalNet_small_lrf_pretrained.pdparams",
    "FocalNet_base_srf": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/FocalNet_base_srf_pretrained.pdparams",
    "FocalNet_base_lrf": "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/FocalNet_base_lrf_pretrained.pdparams",
}

__all__ = list(MODEL_URLS.keys())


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
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class FocalModulation(nn.Layer):
    """Focal modulation: hierarchical depthwise-conv contexts, gated aggregation
    and element-wise modulation of the query.

    Args:
        dim (int): Number of input channels.
        focal_window (int): Kernel size of the first focal level.
        focal_level (int): Number of focal levels.
        focal_factor (int): Kernel size increment between focal levels. Default: 2
        bias (bool): Whether to use bias in the input projection. Default: True
        proj_drop (float): Dropout rate of the output projection. Default: 0.0
        use_postln_in_modulation (bool): Whether to use LayerNorm after modulation. Default: False
        normalize_modulator (bool): Whether to divide the context by (focal_level + 1). Default: False
    """

    def __init__(
        self,
        dim,
        focal_window,
        focal_level,
        focal_factor=2,
        bias=True,
        proj_drop=0.0,
        use_postln_in_modulation=False,
        normalize_modulator=False,
    ):
        super().__init__()
        self.dim = dim
        self.focal_level = focal_level
        self.use_postln_in_modulation = use_postln_in_modulation
        self.normalize_modulator = normalize_modulator

        bias_attr = None if bias else False
        self.f = nn.Linear(dim, 2 * dim + (focal_level + 1), bias_attr=bias_attr)
        self.h = nn.Conv2D(dim, dim, kernel_size=1, stride=1, bias_attr=bias_attr)

        self.act = nn.GELU()
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.focal_layers = nn.LayerList()
        for k in range(focal_level):
            kernel_size = focal_factor * k + focal_window
            self.focal_layers.append(
                nn.Sequential(
                    nn.Conv2D(
                        dim,
                        dim,
                        kernel_size=kernel_size,
                        stride=1,
                        groups=dim,
                        padding=kernel_size // 2,
                        bias_attr=False,
                    ),
                    nn.GELU(),
                )
            )
        if use_postln_in_modulation:
            self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        """x: [B, H, W, C]"""
        C = x.shape[-1]

        # pre linear projection
        x = self.f(x).transpose([0, 3, 1, 2])
        q, ctx, gates = paddle.split(x, [C, C, self.focal_level + 1], axis=1)

        # context aggregation
        ctx_all = 0
        for level in range(self.focal_level):
            ctx = self.focal_layers[level](ctx)
            ctx_all = ctx_all + ctx * gates[:, level : level + 1]
        ctx_global = self.act(ctx.mean(2, keepdim=True).mean(3, keepdim=True))
        ctx_all = ctx_all + ctx_global * gates[:, self.focal_level :]

        # normalize context
        if self.normalize_modulator:
            ctx_all = ctx_all / (self.focal_level + 1)

        # focal modulation
        modulator = self.h(ctx_all)
        x_out = q * modulator
        x_out = x_out.transpose([0, 2, 3, 1])
        if self.use_postln_in_modulation:
            x_out = self.ln(x_out)

        # post linear projection
        x_out = self.proj(x_out)
        x_out = self.proj_drop(x_out)
        return x_out


class FocalNetBlock(nn.Layer):
    """Focal Modulation Network block.

    Args:
        dim (int): Number of input channels.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.0
        drop (float): Dropout rate. Default: 0.0
        drop_path (float): Stochastic depth rate. Default: 0.0
        act_layer (nn.Layer): Activation layer. Default: nn.GELU
        norm_layer (nn.Layer): Normalization layer. Default: nn.LayerNorm
        focal_level (int): Number of focal levels. Default: 1
        focal_window (int): Focal window size at the first focal level. Default: 3
        use_layerscale (bool): Whether to use layerscale. Default: False
        layerscale_value (float): Initial layerscale value. Default: 1e-4
        use_postln (bool): Whether to use LayerNorm after modulation and MLP. Default: False
        use_postln_in_modulation (bool): Whether to use LayerNorm inside modulation. Default: False
        normalize_modulator (bool): Whether to normalize the modulator. Default: False
    """

    def __init__(
        self,
        dim,
        mlp_ratio=4.0,
        drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        focal_level=1,
        focal_window=3,
        use_layerscale=False,
        layerscale_value=1e-4,
        use_postln=False,
        use_postln_in_modulation=False,
        normalize_modulator=False,
    ):
        super().__init__()
        self.use_postln = use_postln

        self.norm1 = norm_layer(dim)
        self.modulation = FocalModulation(
            dim,
            proj_drop=drop,
            focal_window=focal_window,
            focal_level=focal_level,
            use_postln_in_modulation=use_postln_in_modulation,
            normalize_modulator=normalize_modulator,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.gamma_1 = 1.0
        self.gamma_2 = 1.0
        if use_layerscale:
            self.gamma_1 = self.create_parameter(
                shape=[dim],
                default_initializer=nn.initializer.Constant(layerscale_value),
            )
            self.gamma_2 = self.create_parameter(
                shape=[dim],
                default_initializer=nn.initializer.Constant(layerscale_value),
            )

    def forward(self, x, H, W):
        C = x.shape[-1]
        shortcut = x

        # focal modulation
        x = x if self.use_postln else self.norm1(x)
        x = x.reshape([-1, H, W, C])
        x = self.modulation(x).reshape([-1, H * W, C])
        x = x if not self.use_postln else self.norm1(x)

        # FFN
        x = shortcut + self.drop_path(self.gamma_1 * x)
        if self.use_postln:
            x = x + self.drop_path(self.gamma_2 * self.norm2(self.mlp(x)))
        else:
            x = x + self.drop_path(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Layer):
    """Image to patch embedding.

    Args:
        patch_size (int): Patch token size. Default: 4
        in_chans (int): Number of input image channels. Default: 3
        embed_dim (int): Number of output channels. Default: 96
        use_conv_embed (bool): Whether to use overlapped convolutional embedding. Default: False
        norm_layer (nn.Layer, optional): Normalization layer. Default: None
        is_stem (bool): Whether this is the stem (only used with use_conv_embed). Default: False
    """

    def __init__(
        self,
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        use_conv_embed=False,
        norm_layer=None,
        is_stem=False,
    ):
        super().__init__()
        if use_conv_embed:
            # the stem and the downsampling layers use different conv embeddings
            if is_stem:
                kernel_size, padding, stride = 7, 2, 4
            else:
                kernel_size, padding, stride = 3, 1, 2
            self.proj = nn.Conv2D(
                in_chans,
                embed_dim,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
        else:
            self.proj = nn.Conv2D(
                in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
            )
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = self.proj(x)
        H, W = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose([0, 2, 1])  # B, H*W, C
        if self.norm is not None:
            x = self.norm(x)
        return x, H, W


class BasicLayer(nn.Layer):
    """A FocalNet stage: blocks followed by an optional downsampling layer."""

    def __init__(
        self,
        dim,
        out_dim,
        depth,
        mlp_ratio=4.0,
        drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        focal_level=1,
        focal_window=1,
        use_conv_embed=False,
        use_layerscale=False,
        layerscale_value=1e-4,
        use_postln=False,
        use_postln_in_modulation=False,
        normalize_modulator=False,
    ):
        super().__init__()
        self.blocks = nn.LayerList(
            [
                FocalNetBlock(
                    dim=dim,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    drop_path=(
                        drop_path[i] if isinstance(drop_path, list) else drop_path
                    ),
                    norm_layer=norm_layer,
                    focal_level=focal_level,
                    focal_window=focal_window,
                    use_layerscale=use_layerscale,
                    layerscale_value=layerscale_value,
                    use_postln=use_postln,
                    use_postln_in_modulation=use_postln_in_modulation,
                    normalize_modulator=normalize_modulator,
                )
                for i in range(depth)
            ]
        )

        if downsample is not None:
            self.downsample = downsample(
                patch_size=2,
                in_chans=dim,
                embed_dim=out_dim,
                use_conv_embed=use_conv_embed,
                norm_layer=norm_layer,
                is_stem=False,
            )
        else:
            self.downsample = None

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)

        if self.downsample is not None:
            x = x.transpose([0, 2, 1]).reshape([0, -1, H, W])
            x, H, W = self.downsample(x)
        return x, H, W


class FocalNet(nn.Layer):
    """Focal Modulation Networks (FocalNets).

    Args:
        patch_size (int): Patch size. Default: 4
        in_chans (int): Number of input image channels. Default: 3
        class_num (int): Number of classes for classification head. Default: 1000
        embed_dim (int): Patch embedding dimension of the first stage. Default: 96
        depths (list(int)): Depth of each stage. Default: [2, 2, 6, 2]
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim. Default: 4.0
        drop_rate (float): Dropout rate. Default: 0.0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        norm_layer (nn.Layer): Normalization layer. Default: nn.LayerNorm
        patch_norm (bool): Whether to add normalization after patch embedding. Default: True
        focal_levels (list(int)): Number of focal levels at each stage. Default: [2, 2, 2, 2]
        focal_windows (list(int)): Focal window size at each stage. Default: [3, 3, 3, 3]
        use_conv_embed (bool): Whether to use convolutional embedding. Default: False
        use_layerscale (bool): Whether to use layerscale. Default: False
        layerscale_value (float): Value for layerscale. Default: 1e-4
        use_postln (bool): Whether to use LayerNorm after modulation. Default: False
        use_postln_in_modulation (bool): Whether to use LayerNorm inside modulation. Default: False
        normalize_modulator (bool): Whether to normalize the modulator. Default: False
    """

    def __init__(
        self,
        patch_size=4,
        in_chans=3,
        class_num=1000,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        mlp_ratio=4.0,
        drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
        focal_levels=[2, 2, 2, 2],
        focal_windows=[3, 3, 3, 3],
        use_conv_embed=False,
        use_layerscale=False,
        layerscale_value=1e-4,
        use_postln=False,
        use_postln_in_modulation=False,
        normalize_modulator=False,
        **kwargs,
    ):
        super().__init__()
        self.num_layers = len(depths)
        embed_dim = [embed_dim * (2**i) for i in range(self.num_layers)]

        self.class_num = class_num
        self.num_features = embed_dim[-1]

        # split image into non-overlapped (or overlapped) patches
        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim[0],
            use_conv_embed=use_conv_embed,
            norm_layer=norm_layer if patch_norm else None,
            is_stem=True,
        )
        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth decay rule
        dpr = [x.item() for x in paddle.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.LayerList()
        for i_layer in range(self.num_layers):
            is_last = i_layer == self.num_layers - 1
            layer = BasicLayer(
                dim=embed_dim[i_layer],
                out_dim=None if is_last else embed_dim[i_layer + 1],
                depth=depths[i_layer],
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[sum(depths[:i_layer]) : sum(depths[: i_layer + 1])],
                norm_layer=norm_layer,
                downsample=None if is_last else PatchEmbed,
                focal_level=focal_levels[i_layer],
                focal_window=focal_windows[i_layer],
                use_conv_embed=use_conv_embed,
                use_layerscale=use_layerscale,
                layerscale_value=layerscale_value,
                use_postln=use_postln,
                use_postln_in_modulation=use_postln_in_modulation,
                normalize_modulator=normalize_modulator,
            )
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        self.head = (
            nn.Linear(self.num_features, class_num) if class_num > 0 else nn.Identity()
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
        x, H, W = self.patch_embed(x)
        x = self.pos_drop(x)
        for layer in self.layers:
            x, H, W = layer(x, H, W)
        x = self.norm(x)  # B, L, C
        x = x.mean(axis=1)  # global average pooling over tokens
        return x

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


def FocalNet_tiny_srf(pretrained=False, use_ssld=False, **kwargs):
    model = FocalNet(
        depths=[2, 2, 6, 2], embed_dim=96, focal_levels=[2, 2, 2, 2], **kwargs
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["FocalNet_tiny_srf"], use_ssld=use_ssld
    )
    return model


def FocalNet_tiny_lrf(pretrained=False, use_ssld=False, **kwargs):
    model = FocalNet(
        depths=[2, 2, 6, 2], embed_dim=96, focal_levels=[3, 3, 3, 3], **kwargs
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["FocalNet_tiny_lrf"], use_ssld=use_ssld
    )
    return model


def FocalNet_small_srf(pretrained=False, use_ssld=False, **kwargs):
    model = FocalNet(
        depths=[2, 2, 18, 2], embed_dim=96, focal_levels=[2, 2, 2, 2], **kwargs
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["FocalNet_small_srf"], use_ssld=use_ssld
    )
    return model


def FocalNet_small_lrf(pretrained=False, use_ssld=False, **kwargs):
    model = FocalNet(
        depths=[2, 2, 18, 2], embed_dim=96, focal_levels=[3, 3, 3, 3], **kwargs
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["FocalNet_small_lrf"], use_ssld=use_ssld
    )
    return model


def FocalNet_base_srf(pretrained=False, use_ssld=False, **kwargs):
    model = FocalNet(
        depths=[2, 2, 18, 2], embed_dim=128, focal_levels=[2, 2, 2, 2], **kwargs
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["FocalNet_base_srf"], use_ssld=use_ssld
    )
    return model


def FocalNet_base_lrf(pretrained=False, use_ssld=False, **kwargs):
    model = FocalNet(
        depths=[2, 2, 18, 2], embed_dim=128, focal_levels=[3, 3, 3, 3], **kwargs
    )
    _load_pretrained(
        pretrained, model, MODEL_URLS["FocalNet_base_lrf"], use_ssld=use_ssld
    )
    return model

# SPDX-License-Identifier: Apache-2.0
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
#
# PaddlePaddle port of NVLabs MambaVision.

from ....utils.save_load import load_dygraph_pretrain
from .mambavision_impl.mamba_vision import build_mambavision

_WEIGHTS_BASE_URL = (
    "https://git.aistudio.baidu.com/api/v1/repos/"
    "MambaVision/MambaVision/media"
)

MODEL_URLS = {
    "MambaVision_T": f"{_WEIGHTS_BASE_URL}/mambavision_tiny_1k.pdparams",
    "MambaVision_T2": f"{_WEIGHTS_BASE_URL}/mambavision_tiny2_1k.pdparams",
    "MambaVision_S": f"{_WEIGHTS_BASE_URL}/mambavision_small_1k.pdparams",
    "MambaVision_B": f"{_WEIGHTS_BASE_URL}/mambavision_base_1k.pdparams",
    "MambaVision_B_21K": f"{_WEIGHTS_BASE_URL}/mambavision_base_21k.pdparams",
    "MambaVision_L": f"{_WEIGHTS_BASE_URL}/mambavision_large_1k.pdparams",
    "MambaVision_L_21K": f"{_WEIGHTS_BASE_URL}/mambavision_large_21k.pdparams",
    "MambaVision_L2": f"{_WEIGHTS_BASE_URL}/mambavision_large2_1k.pdparams",
    "MambaVision_L2_512_21K":
    f"{_WEIGHTS_BASE_URL}/mambavision_L2_21k_240m_512.pdparams",
    "MambaVision_L3_256_21K":
    f"{_WEIGHTS_BASE_URL}/mambavision_L3_21k_740m_256.pdparams",
    "MambaVision_L3_512_21K":
    f"{_WEIGHTS_BASE_URL}/mambavision_L3_21k_740m_512.pdparams",
}

_VARIANTS = {
    "MambaVision_T": "mamba_vision_T",
    "MambaVision_T2": "mamba_vision_T2",
    "MambaVision_S": "mamba_vision_S",
    "MambaVision_B": "mamba_vision_B",
    "MambaVision_B_21K": "mamba_vision_B_21k",
    "MambaVision_L": "mamba_vision_L",
    "MambaVision_L_21K": "mamba_vision_L_21k",
    "MambaVision_L2": "mamba_vision_L2",
    "MambaVision_L2_512_21K": "mamba_vision_L2_512_21k",
    "MambaVision_L3_256_21K": "mamba_vision_L3_256_21k",
    "MambaVision_L3_512_21K": "mamba_vision_L3_512_21k",
}

__all__ = list(_VARIANTS)


def _build(variant, pretrained=False, use_ssld=False, **kwargs):
    del use_ssld
    class_num = kwargs.pop("class_num", 1000)
    checkpoint = pretrained if isinstance(pretrained, str) else None
    model = build_mambavision(
        _VARIANTS[variant],
        pretrained=checkpoint,
        num_classes=class_num,
        **kwargs,
    )
    if pretrained is True:
        load_dygraph_pretrain(model, MODEL_URLS[variant])
    return model


def MambaVision_T(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_T", pretrained, use_ssld, **kwargs)


def MambaVision_T2(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_T2", pretrained, use_ssld, **kwargs)


def MambaVision_S(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_S", pretrained, use_ssld, **kwargs)


def MambaVision_B(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_B", pretrained, use_ssld, **kwargs)


def MambaVision_B_21K(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_B_21K", pretrained, use_ssld, **kwargs)


def MambaVision_L(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_L", pretrained, use_ssld, **kwargs)


def MambaVision_L_21K(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_L_21K", pretrained, use_ssld, **kwargs)


def MambaVision_L2(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_L2", pretrained, use_ssld, **kwargs)


def MambaVision_L2_512_21K(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_L2_512_21K", pretrained, use_ssld, **kwargs)


def MambaVision_L3_256_21K(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_L3_256_21K", pretrained, use_ssld, **kwargs)


def MambaVision_L3_512_21K(pretrained=False, use_ssld=False, **kwargs):
    return _build("MambaVision_L3_512_21K", pretrained, use_ssld, **kwargs)

#!/usr/bin/env bash
# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$here/../../.." && pwd)"
variant="${VARIANT:-mobileclip_s0}"
: "${WEIGHTS_DIR:?Set WEIGHTS_DIR to the downloaded model space weights/ directory}"
: "${INPUTS_DIR:?Set INPUTS_DIR to the downloaded model space inputs/ directory}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
exec "${PYTHON_BIN:-python}" "$here/run.py" \
    --repo "$repo_root" --variant "$variant" --weights-dir "$WEIGHTS_DIR" \
    --prepared-inputs "$INPUTS_DIR/$variant" --mode "${MODE:-both}" \
    --steps "${STEPS:-20}" --learning-rate "${LEARNING_RATE:-1e-5}" \
    --output "${RESULTS_DIR:-$repo_root/output/cinn/$variant}" "$@"

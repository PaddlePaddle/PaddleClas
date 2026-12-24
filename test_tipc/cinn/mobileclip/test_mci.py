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
"""Check complete gradients/state across guarded MCi training components."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("MIN_GRAPH_SIZE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import paddle
from paddle import nn
from ppcls.arch.backbone.model_zoo.mobileclip import _MCi

from run import (
    ATOL,
    RTOL,
    preserve_batch_norm_training,
    preserve_mci_training,
    profiler,
    trace_executions,
)


class Network(nn.Layer):
    def __init__(self):
        super().__init__()
        self.image_encoder = _MCi([1, 1, 1, 1], [8, 16, 32, 32])
        self.head = nn.Linear(512, 4)

    def forward(self, inputs):
        return self.head(self.image_encoder(inputs))


@unittest.skipUnless(paddle.is_compiled_with_cuda(), "Requires CUDA/CINN")
class MCiTrainingTest(unittest.TestCase):
    def test_complete_gradients_state_and_cinn_execution(self):
        paddle.set_device("gpu:0")
        inputs = paddle.to_tensor(
            np.random.default_rng(23).normal(size=(2, 3, 64, 64)).astype("float32")
        )
        target = paddle.to_tensor(
            np.random.default_rng(24).normal(size=(2, 4)).astype("float32")
        )
        snapshots = {}
        with tempfile.TemporaryDirectory() as folder:
            for backend in ("dynamic", "cinn"):
                paddle.seed(23)
                raw = Network()
                if backend == "cinn":
                    keys = tuple(raw.state_dict())
                    identities = [id(value) for value in raw.parameters()]
                    preserve_batch_norm_training(raw, paddle)
                    guarded = preserve_mci_training(raw, paddle)
                    self.assertIn("image_encoder.patch_embed.0", guarded)
                    self.assertIn("image_encoder.network.0.0.convffn", guarded)
                    self.assertIn("image_encoder.network.7.0.token_mixer", guarded)
                    self.assertIn("image_encoder.head", guarded)
                    self.assertEqual(tuple(raw.state_dict()), keys)
                    self.assertEqual(
                        [id(value) for value in raw.parameters()], identities
                    )
                    model = paddle.jit.to_static(raw, backend="CINN", full_graph=False)
                else:
                    model = raw
                model.train()
                optimizer = paddle.optimizer.SGD(1e-5, parameters=model.parameters())
                snapshots[backend] = []
                trace = Path(folder) / (backend + ".json")
                with profiler(paddle, trace):
                    for _ in range(3):
                        loss = (model(inputs) - target).square().mean()
                        loss.backward()
                        values = {"loss": loss.numpy().copy()}
                        values.update(
                            {
                                "gradient/" + key: value.grad.numpy().copy()
                                for key, value in raw.named_parameters()
                                if value.grad is not None
                            }
                        )
                        optimizer.step()
                        optimizer.clear_grad()
                        values.update(
                            {
                                "state/" + key: value.numpy().copy()
                                for key, value in raw.state_dict().items()
                            }
                        )
                        snapshots[backend].append(values)
                    paddle.device.synchronize()
                if backend == "cinn":
                    self.assertGreater(trace_executions(trace), 0)
                model.eval()
                self.assertTrue(np.isfinite(model(inputs).numpy()).all())
            for step, (dynamic, cinn) in enumerate(
                zip(snapshots["dynamic"], snapshots["cinn"])
            ):
                self.assertEqual(dynamic.keys(), cinn.keys())
                for key in dynamic:
                    np.testing.assert_allclose(
                        dynamic[key],
                        cinn[key],
                        rtol=RTOL,
                        atol=ATOL,
                        err_msg=f"step={step + 1}, {key}",
                    )


if __name__ == "__main__":
    unittest.main()

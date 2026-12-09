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
"""Paired MobileCLIP CINN training and image/text inference on saved inputs."""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

VARIANTS = (
    "mobileclip_s0",
    "mobileclip_s1",
    "mobileclip_s2",
    "mobileclip_b",
    "mobileclip_blt",
)
CLASSIFIERS = (
    "MobileCLIP_S0",
    "MobileCLIP_S1",
    "MobileCLIP_S2",
    "MobileCLIP_B",
    "MobileCLIP_B_LT",
)
RTOL, ATOL = 2e-3, 2e-5


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def profiler(paddle, path):
    def export_trace(instance):
        instance.export(str(path), "json")

    return paddle.profiler.Profiler(
        targets=[
            paddle.profiler.ProfilerTarget.CPU,
            paddle.profiler.ProfilerTarget.GPU,
        ],
        on_trace_ready=export_trace,
    )


def trace_executions(path):
    data = json.loads(path.read_text())
    return sum(
        "cinn_jit" in row.get("name", "").lower() for row in data.get("traceEvents", [])
    )


def sampled_arrays(named_values):
    output = {}
    for name, value in named_values:
        if value is None:
            continue
        array = value.numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite tensor: {name}")
        flat = array.reshape(-1)
        indices = np.linspace(
            0, max(0, flat.size - 1), min(128, flat.size), dtype="int64"
        )
        output[name] = flat[indices].copy()
    if not output:
        raise ValueError("No tensors were collected")
    return output


def preserve_batch_norm_training(model, paddle):
    from paddle.jit.sot import psdb

    class NativeTrainingBatchNorm(paddle.nn.BatchNorm2D):
        def forward(self, inputs):
            if self.training:
                # Primitive BN uses biased running variance, unlike eager cuDNN.
                # Keep training BN eager; adjacent subgraphs still use CINN.
                psdb.fallback(recursive=True)
            return super().forward(inputs)

    names = []
    for name, layer in model.named_sublayers():
        if isinstance(layer, paddle.nn.BatchNorm2D):
            # Preserve tensor identity, checkpoint keys, and all layer settings.
            layer.__class__ = NativeTrainingBatchNorm
            names.append(name)
    return names


def preserve_attention_training(model, paddle):
    from paddle.jit.sot import psdb
    from ppcls.arch.backbone.model_zoo.mobileclip import _Attention

    class NativeTrainingLayerNorm(paddle.nn.LayerNorm):
        def forward(self, inputs):
            if self.training:
                psdb.fallback(recursive=True)
            return super().forward(inputs)

    class NativeTrainingGELU(paddle.nn.GELU):
        def forward(self, inputs):
            if self.training:
                psdb.fallback(recursive=True)
            return super().forward(inputs)

    class NativeTrainingLinear(paddle.nn.Linear):
        def forward(self, inputs):
            if self.training:
                psdb.fallback(recursive=True)
            return super().forward(inputs)

    class NativeTrainingAttention(_Attention):
        def forward(self, *inputs, **kwargs):
            if self.training:
                psdb.fallback(recursive=True)
            return super().forward(*inputs, **kwargs)

    replacements = (
        (paddle.nn.LayerNorm, NativeTrainingLayerNorm),
        (paddle.nn.GELU, NativeTrainingGELU),
        (paddle.nn.Linear, NativeTrainingLinear),
        (_Attention, NativeTrainingAttention),
    )
    names = []
    for name, layer in model.named_sublayers():
        for original, replacement in replacements:
            if isinstance(layer, original):
                layer.__class__ = replacement
                names.append(name)
                break
    return names


def preserve_mci_training(model, paddle):
    """Keep sensitive MCi components native; residual subgraphs may use CINN."""
    from paddle.jit.sot import psdb
    from ppcls.arch.backbone.model_zoo import mobileclip

    def replacement(base):
        class NativeTrainingComponent(base):
            def forward(self, *inputs, **kwargs):
                if self.training:
                    psdb.fallback(recursive=True)
                return super().forward(*inputs, **kwargs)

        return NativeTrainingComponent

    bases = [
        getattr(mobileclip, name)
        for name in ["_FusedConv", "_ConvFFN", "_SpatialAttention", "_Projection"]
    ]
    replacements = [(base, replacement(base)) for base in bases]
    names = []
    for name, layer in model.named_sublayers():
        for base, native in replacements:
            if isinstance(layer, base):
                layer.__class__ = native
                names.append(name)
                break
    return names


def worker(args):
    guarded_attention = args.variant in ("mobileclip_b", "mobileclip_blt")
    guarded_mci = args.variant == "mobileclip_s1"
    if args.backend == "cinn" and (guarded_attention or guarded_mci):
        # Graph breaks leave valid remaining model subgraphs below SOT's
        # default size threshold. Require those subgraphs to execute with CINN.
        os.environ["MIN_GRAPH_SIZE"] = "1"
    runner_sha256 = digest(Path(__file__))
    sys.path.insert(0, str(args.repo))
    import paddle
    from ppcls.arch.backbone.model_zoo import mobileclip
    from ppcls.loss.celoss import CELoss

    paddle.set_device("cpu")
    paddle.seed(23)
    np.random.seed(23)
    factory = getattr(mobileclip, CLASSIFIERS[VARIANTS.index(args.variant)])
    model = factory(pretrained=False, class_num=1000)
    weights = paddle.load(str(args.image_weights))
    expected = {name for name in model.state_dict() if not name.startswith("head.")}
    if set(weights) != expected:
        raise ValueError(
            f"Image checkpoint keys differ: missing={expected-set(weights)}, extra={set(weights)-expected}"
        )
    model.set_state_dict(dict(model.state_dict(), **weights))
    init_digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        init_digest.update(name.encode())
        init_digest.update(tensor.numpy().tobytes())
    initial_sha = init_digest.hexdigest()
    destination = args.output / args.backend
    np.savez_compressed(
        destination / "initial_head.npz",
        **{
            k: v.numpy() for k, v in model.state_dict().items() if k.startswith("head.")
        },
    )
    paddle.set_device("gpu:0")
    model.to("gpu:0")
    raw = model
    native_training_bn = []
    native_training_attention = []
    native_training_mci = []
    if args.backend == "cinn":
        native_training_bn = preserve_batch_norm_training(model, paddle)
        if guarded_attention:
            native_training_attention = preserve_attention_training(model, paddle)
        if guarded_mci:
            native_training_mci = preserve_mci_training(model, paddle)
        model = paddle.jit.to_static(model, backend="CINN", full_graph=False)
    images = paddle.to_tensor(np.load(args.output / "classification_images.npy"))
    labels = paddle.to_tensor(
        np.load(args.output / "classification_labels.npy"), dtype="int64"
    )
    classification_batch_size = int(images.shape[0])
    model.eval()
    with paddle.no_grad():
        for _ in range(args.warmup):
            initial_logits = model(images)
        np.save(
            destination / "classification_initial_logits.npy", initial_logits.numpy()
        )
    model.train()
    optimizer = paddle.optimizer.SGD(
        learning_rate=args.learning_rate, parameters=model.parameters()
    )
    criterion = CELoss(epsilon=0.1)
    losses = []
    with (destination / "loss.jsonl").open("w") as handle:
        for step in range(1, args.steps + 1):
            capture = (
                profiler(paddle, destination / "training.paddle_trace.json")
                if args.backend == "cinn" and step == 1
                else nullcontext()
            )
            paddle.device.synchronize()
            start = time.perf_counter()
            with capture:
                logits = model(images)
                loss = criterion(logits, labels)["CELoss"]
                loss.backward()
                if step == 1:
                    values = sampled_arrays(
                        (name, parameter.grad)
                        for name, parameter in raw.named_parameters()
                    )
                    np.savez_compressed(
                        destination / "first_gradient_samples.npz", **values
                    )
                optimizer.step()
                optimizer.clear_grad()
                paddle.device.synchronize()
            value = float(loss)
            if not np.isfinite(value):
                raise ValueError("Non-finite training loss")
            row = {"step": step, "loss": value, "seconds": time.perf_counter() - start}
            losses.append(value)
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print(json.dumps(row), flush=True)
    np.savez_compressed(
        destination / "final_parameter_samples.npz",
        **sampled_arrays(raw.state_dict().items()),
    )
    parameter_names = [
        name
        for name, parameter in raw.named_parameters()
        if not parameter.stop_gradient
    ]
    model.eval()
    with paddle.no_grad():
        trained_logits = model(images)
    np.save(destination / "classification_trained_logits.npy", trained_logits.numpy())
    image_parameter_count = sum(int(np.prod(p.shape)) for p in raw.parameters())
    del raw, model, optimizer, weights, images, labels, logits, loss, initial_logits
    gc.collect()
    paddle.device.cuda.empty_cache()

    # The full, original image/text checkpoint is independent of the classifier training.
    paddle.set_device("cpu")
    full = mobileclip.MobileCLIP(args.variant)
    weights = paddle.load(str(args.full_weights))
    if set(weights) != set(full.state_dict()):
        raise ValueError("Full checkpoint keys differ from the model")
    full.set_state_dict(weights)
    full_parameter_count = sum(int(np.prod(p.shape)) for p in full.parameters())
    del weights
    paddle.set_device("gpu:0")
    full.to("gpu:0")
    full.eval()
    if args.backend == "cinn":
        full = paddle.jit.to_static(full, backend="CINN", full_graph=False)
    with np.load(args.output / "image_text_inputs.npz") as fixture:
        image = paddle.to_tensor(fixture["image"])
        tokens = paddle.to_tensor(fixture["tokens"], dtype="int64")
    timings = []
    with paddle.no_grad():
        for _ in range(args.warmup):
            features = full(image, tokens)
        for _ in range(args.runs):
            paddle.device.synchronize()
            start = time.perf_counter()
            features = full(image, tokens)
            paddle.device.synchronize()
            timings.append(time.perf_counter() - start)
        capture = (
            profiler(paddle, destination / "inference.paddle_trace.json")
            if args.backend == "cinn"
            else nullcontext()
        )
        with capture:
            image_features, text_features, scale = full(image, tokens)
            logits = scale * image_features @ text_features.transpose([1, 0])
            paddle.device.synchronize()
    outputs = {
        "image_features": image_features.numpy(),
        "text_features": text_features.numpy(),
        "logit_scale": scale.numpy(),
        "logits_per_image": logits.numpy(),
    }
    if not all(np.isfinite(value).all() for value in outputs.values()):
        raise ValueError("Non-finite inference output")
    np.savez_compressed(destination / "image_text_outputs.npz", **outputs)
    counts = {}
    if args.backend == "cinn":
        counts = {
            name: trace_executions(destination / f"{name}.paddle_trace.json")
            for name in ("training", "inference")
        }
        if not all(counts.values()):
            raise ValueError(
                "No actual CINN execution observed in training or inference"
            )
    result = {
        "variant": args.variant,
        "backend": args.backend,
        "steps": args.steps,
        "losses": losses,
        "dtype": "float32",
        "seed": 23,
        "learning_rate": args.learning_rate,
        "optimizer": "SGD",
        "label_smoothing": 0.1,
        "classification_batch_size": classification_batch_size,
        "training_scope": f"Full image encoder and a new 1000-class head; {classification_batch_size} saved real ImageNet samples; functional/numerical check, not ImageNet accuracy acceptance",
        "inference_scope": "Full pretrained image/text model; saved synthetic image/token fixture from the original conversion check",
        "gradient_parameter_comparison_scope": "128 evenly spaced elements per tensor; first-step gradient and final parameters/buffers",
        "image_classifier_parameter_count": image_parameter_count,
        "full_image_text_parameter_count": full_parameter_count,
        "initial_classifier_state_sha256": initial_sha,
        "learned_parameter_names": parameter_names,
        "full_weights_sha256": digest(args.full_weights),
        "image_weights_sha256": digest(args.image_weights),
        "cinn_operator_executions": counts,
        "native_training_batch_norm_layers": native_training_bn,
        "native_training_attention_layers": native_training_attention,
        "native_training_mci_components": native_training_mci,
        "min_graph_size": int(os.environ.get("MIN_GRAPH_SIZE", "10")),
        "compiled_scope": "SOT full_graph=False; native training BatchNorm; B/B-LT also keep training attention, LayerNorm, GELU and Linear native; S1 keeps fused convolutions, convolutional FFNs, spatial attention and projection native, with residual subgraphs eligible for CINN; remaining subgraphs use CINN; eval stays eligible for CINN; actual CINN execution required for both tasks",
        "inference_seconds": timings,
        "paddle_version": paddle.__version__,
        "gpu": paddle.device.cuda.get_device_name(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.repo, text=True
        ).strip(),
        "runner_sha256": runner_sha256,
    }
    save_json(destination / "result.json", result)


def compare(args):
    reports = {
        name: json.loads((args.output / name / "result.json").read_text())
        for name in ("dynamic", "cinn")
    }
    checks = {
        "initial_state_identical": reports["dynamic"]["initial_classifier_state_sha256"]
        == reports["cinn"]["initial_classifier_state_sha256"]
    }
    differences = {}
    state_failures = {}
    for artifact in (
        "initial_head.npz",
        "first_gradient_samples.npz",
        "final_parameter_samples.npz",
        "image_text_outputs.npz",
    ):
        with np.load(args.output / "dynamic" / artifact) as left, np.load(
            args.output / "cinn" / artifact
        ) as right:
            same = set(left.files) == set(right.files)
            checks[artifact] = same and all(
                np.allclose(
                    left[key], right[key], rtol=RTOL, atol=ATOL, equal_nan=False
                )
                for key in left.files
            )
            if artifact == "final_parameter_samples.npz" and same:
                for key in left.files:
                    if not np.allclose(left[key], right[key], rtol=RTOL, atol=ATOL):
                        state_failures[key] = float(
                            np.abs(left[key] - right[key]).max()
                        )
                parameters = set(reports["dynamic"].get("learned_parameter_names", []))
                if parameters:
                    checks["final_learned_parameters"] = all(
                        key not in state_failures for key in parameters
                    )
                    checks["final_running_buffers"] = all(
                        key not in state_failures
                        for key in set(left.files) - parameters
                    )
            differences[artifact] = (
                max(
                    (
                        float(np.abs(left[key] - right[key]).max(initial=0))
                        for key in left.files
                    ),
                    default=0,
                )
                if same
                else None
            )
    left = np.load(args.output / "dynamic/classification_initial_logits.npy")
    right = np.load(args.output / "cinn/classification_initial_logits.npy")
    checks["classification_initial_logits"] = bool(
        np.allclose(left, right, rtol=RTOL, atol=ATOL)
    )
    differences["classification_initial_logits"] = float(np.abs(left - right).max())
    trained_left = args.output / "dynamic/classification_trained_logits.npy"
    trained_right = args.output / "cinn/classification_trained_logits.npy"
    if trained_left.exists() and trained_right.exists():
        left, right = np.load(trained_left), np.load(trained_right)
        checks["classification_trained_logits"] = bool(
            np.allclose(left, right, rtol=RTOL, atol=ATOL)
        )
        differences["classification_trained_logits"] = float(np.abs(left - right).max())
    for backend in ("dynamic", "cinn"):
        rows = [
            json.loads(line)
            for line in (args.output / backend / "loss.jsonl").read_text().splitlines()
        ]
        checks[f"{backend}_complete_steps"] = [row["step"] for row in rows] == list(
            range(1, args.steps + 1)
        ) and all(np.isfinite(row["loss"]) for row in rows)
    checks["all_step_losses"] = bool(
        np.allclose(
            reports["dynamic"]["losses"],
            reports["cinn"]["losses"],
            rtol=RTOL,
            atol=ATOL,
        )
    )
    differences["losses"] = float(
        np.abs(
            np.array(reports["dynamic"]["losses"]) - np.array(reports["cinn"]["losses"])
        ).max()
    )
    checks["cinn_executed_in_both_tasks"] = all(
        reports["cinn"]["cinn_operator_executions"].values()
    )
    result = {
        "variant": args.variant,
        "passed": all(checks.values()),
        "checks": checks,
        "max_abs_differences": differences,
        "final_state_tensors_outside_tolerance": state_failures,
        "final_state_comparison": "Sampled learnable parameters and running buffers; strict state failure remains a failed comparison",
        "rtol": RTOL,
        "atol": ATOL,
        "scope": {
            "training": reports["dynamic"]["training_scope"],
            "inference": reports["dynamic"]["inference_scope"],
        },
    }
    save_json(args.output / "comparison.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        raise SystemExit(
            "MobileCLIP numerical comparison failed; raw artifacts retained"
        )


def prepare(args):
    from PIL import Image, ImageOps

    size = 256 if args.variant in VARIANTS[:3] else 224
    samples = [
        line.split()
        for line in args.samples_file.read_text().splitlines()
        if line.strip()
    ]
    if len(samples) != 2:
        raise ValueError(
            "This small-sample check requires an explicit two-row sample list"
        )
    images, labels, manifest = [], [], []
    for relative, label in samples:
        path = args.dataset_root / relative
        with Image.open(path) as image:
            image = ImageOps.fit(
                image.convert("RGB"),
                (size, size),
                method=Image.Resampling.BILINEAR,
                centering=(0.5, 0.5),
            )
            images.append(np.asarray(image, dtype="float32").transpose(2, 0, 1) / 255.0)
        labels.append(int(label))
        manifest.append(
            {"source": str(path), "label": int(label), "sha256": digest(path)}
        )
    np.save(args.output / "classification_images.npy", np.stack(images))
    np.save(
        args.output / "classification_labels.npy",
        np.array(labels, dtype="int64").reshape(-1, 1),
    )
    with np.load(args.fixture) as source:
        np.savez_compressed(
            args.output / "image_text_inputs.npz",
            image=source["image"],
            tokens=source["tokens"],
        )
    save_json(
        args.output / "input_manifest.json",
        {
            "classification_samples": manifest,
            "classification_preprocess": "RGB, bilinear aspect-preserving center fit, NCHW float32 [0,1]",
            "image_text_fixture_sha256": digest(args.fixture),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--samples-file", type=Path)
    parser.add_argument(
        "--prepared-inputs",
        type=Path,
        help="Saved classification arrays and image_text_inputs.npz",
    )
    parser.add_argument("--mode", choices=("both", "dynamic", "cinn"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--backend", choices=("dynamic", "cinn"))
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    for name in ("repo", "weights_dir", "dataset_root", "samples_file", "output"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    if args.steps < 1 or args.warmup < 1 or args.runs < 1 or args.learning_rate <= 0:
        parser.error("Steps, warmup, runs and learning rate must be positive")
    args.full_weights = args.weights_dir / args.variant / f"{args.variant}.pdparams"
    args.image_weights = (
        args.weights_dir / args.variant / f"{args.variant}_image.pdparams"
    )
    args.fixture = args.weights_dir / args.variant / "fixture_42.npz"
    if args.backend:
        worker(args)
        return
    if args.compare_only:
        compare(args)
        return
    if args.prepared_inputs:
        args.prepared_inputs = args.prepared_inputs.resolve()
    elif not args.dataset_root or not args.samples_file:
        parser.error(
            "Provide --prepared-inputs, or both --dataset-root and --samples-file"
        )
    backends = ("dynamic", "cinn") if args.mode == "both" else (args.mode,)
    if (args.mode == "both" and args.output.exists()) or any(
        (args.output / backend).exists() for backend in backends
    ):
        parser.error(
            "Choose a fresh output directory; backend outputs are never overwritten"
        )
    if args.output.exists():
        if not args.prepared_inputs:
            parser.error("Resuming a paired run requires --prepared-inputs")
        for name in (
            "classification_images.npy",
            "classification_labels.npy",
            "image_text_inputs.npz",
        ):
            if digest(args.output / name) != digest(args.prepared_inputs / name):
                parser.error("Saved paired inputs differ: " + name)
    else:
        args.output.mkdir(parents=True)
        if args.prepared_inputs:
            import shutil

            for name in (
                "classification_images.npy",
                "classification_labels.npy",
                "image_text_inputs.npz",
                "input_manifest.json",
            ):
                shutil.copyfile(args.prepared_inputs / name, args.output / name)
        else:
            prepare(args)
    for backend in backends:
        destination = args.output / backend
        destination.mkdir()
        env = dict(
            os.environ,
            NVIDIA_TF32_OVERRIDE="0",
            FLAGS_allocator_strategy="auto_growth",
            FLAGS_cudnn_deterministic="1",
            OMP_NUM_THREADS="4",
        )
        env.pop("FLAGS_use_cinn", None)
        env.pop("FLAGS_prim_all", None)
        with (destination / "run.log").open("w") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--backend",
                    backend,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        if process.returncode:
            raise SystemExit(f"{backend} failed: {destination/'run.log'}")
    if args.mode == "both":
        compare(args)


if __name__ == "__main__":
    main()

"""Export a PaDiM-Lite scorer to ONNX and make fp16 / int8 variants for mobile.

Why ONNX: one graph (backbone + Mahalanobis scoring + blur) that runs with ONNX Runtime on
Android/iOS (including from Flutter), and converts to TFLite later if needed.

Variants
    fp32  exact export
    fp16  weights and compute in half precision (inputs/outputs stay float32)
    int8  dynamic quantization of the backbone convolutions only: int8 weights, activation
          ranges measured per image at runtime. Everything after the backbone (Mahalanobis
          distance, blur, max) stays float.
          Why not static (calibrated) int8: calibration sees only defect-free tiles, so a
          defect's activations fall outside the calibrated ranges and are clipped. The model
          then scores defects like normal fabric. Quantizing the blur Conv statically even
          clipped every map to the same value (all scores tied).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

INPUT, OUT_MAP, OUT_SCORE = "image", "anomaly_map", "score"


def export_onnx(scorer: torch.nn.Module, path: str | Path, image_size: int = 256, opset: int = 17) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scorer = scorer.to("cpu").eval()
    x = torch.rand(1, 3, image_size, image_size)
    torch.onnx.export(
        scorer,
        (x,),
        str(path),
        input_names=[INPUT],
        output_names=[OUT_MAP, OUT_SCORE],
        dynamic_axes={INPUT: {0: "batch"}, OUT_MAP: {0: "batch"}, OUT_SCORE: {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    import onnx

    onnx.checker.check_model(str(path))
    return path


def to_fp16(src: str | Path, dst: str | Path) -> Path:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(src))
    # ReduceMax (image score) breaks the converter's output-cast handling; the Mahalanobis part
    # (MatMul/Einsum/Sqrt) is also kept in fp32 because squared distances can exceed fp16 range.
    block = list(float16.DEFAULT_OP_BLOCK_LIST) + ["ReduceMax", "MatMul", "Einsum", "Sqrt", "ReduceSum", "Mul", "Sub", "Clip", "Max"]
    model16 = float16.convert_float_to_float16(model, keep_io_types=True, op_block_list=block)
    onnx.save(model16, str(dst))
    return Path(dst)


def to_int8(src: str | Path, dst: str | Path, calib_images: np.ndarray | None = None) -> Path:
    """Dynamic int8 quantization of the backbone Conv layers (``calib_images`` is ignored; kept for API compatibility)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = Path(dst).with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    # Only the backbone's convolutions; the scoring head (incl. the blur Conv) stays float.
    backbone_convs = [n.name for n in onnx.load(str(pre)).graph.node if n.op_type == "Conv" and n.name.startswith("/embedder/backbone/")]
    if not backbone_convs:
        raise RuntimeError("no backbone Conv nodes found; check the exported node names")
    quantize_dynamic(
        str(pre),
        str(dst),
        op_types_to_quantize=["Conv"],
        nodes_to_quantize=backbone_convs,
        weight_type=QuantType.QUInt8,
    )
    pre.unlink(missing_ok=True)
    return Path(dst)


def session(path: str | Path, threads: int = 1):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def ort_latency_ms(path: str | Path, threads: int = 1, runs: int = 30, warmup: int = 5, image_size: int = 256) -> float:
    sess = session(path, threads)
    x = np.random.rand(1, 3, image_size, image_size).astype(np.float32)
    t = []
    for i in range(warmup + runs):
        t0 = time.perf_counter()
        sess.run(None, {INPUT: x})
        if i >= warmup:
            t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def ort_predict(path: str | Path, loader, threads: int = 4):
    sess = session(path, threads)
    maps, scores, masks, labels = [], [], [], []
    for x, m, y in loader:
        amap, s = sess.run(None, {INPUT: x.numpy().astype(np.float32)})
        maps.append(torch.from_numpy(amap).squeeze(1).half())
        scores.append(torch.from_numpy(s).float())
        masks.append(m)
        labels.append(torch.as_tensor(y))
    return torch.cat(maps), torch.cat(scores), torch.cat(masks), torch.cat(labels)


def file_mb(path: str | Path) -> float:
    return Path(path).stat().st_size / 1e6

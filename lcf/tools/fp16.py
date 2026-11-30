"""Convert an ONNX model (with external data, >2 GB OK) to fp16 weights with fp32 inputs/outputs.

Two fixes on top of onnxconverter-common's converter:
* shape inference is run from disk first (in-memory inference fails above 2 GB), so the converter
  knows where to insert casts;
* model-internal Cast(->float32) nodes (e.g. attention-mask building) are retargeted to float16,
  otherwise they feed float32 into fp16 Mul/Add nodes and the model fails to load.
"""
from __future__ import annotations

import os
import sys


def convert(src: str, dst: str) -> int:
    import onnx
    from onnxconverter_common import float16

    inferred = src.replace(".onnx", ".inferred.onnx")
    onnx.shape_inference.infer_shapes_path(src, inferred)
    try:
        m = onnx.load(inferred, load_external_data=True)
    finally:
        os.remove(inferred)
    m = float16.convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
    del m.graph.value_info[:]          # stale annotations; ORT re-infers types at load time
    outputs = {o.name for o in m.graph.output}
    fixed = 0
    for n in m.graph.node:
        if n.op_type == "Cast" and not any(o in outputs for o in n.output):
            for a in n.attribute:
                if a.name == "to" and a.i == onnx.TensorProto.FLOAT:
                    a.i = onnx.TensorProto.FLOAT16
                    fixed += 1
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    data = os.path.basename(dst).replace(".onnx", ".data")
    if os.path.exists(os.path.join(os.path.dirname(dst), data)):
        os.remove(os.path.join(os.path.dirname(dst), data))
    onnx.save(m, dst, save_as_external_data=True, all_tensors_to_one_file=True, location=data,
              size_threshold=1024)
    return fixed


if __name__ == "__main__":
    print("retargeted casts:", convert(sys.argv[1], sys.argv[2]))

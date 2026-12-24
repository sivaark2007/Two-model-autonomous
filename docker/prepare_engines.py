#!/usr/bin/env python3
"""Make sure TensorRT engines exist for *this* GPU + TensorRT version.

TensorRT .engine files only work on the GPU type and TensorRT version they
were built with. So engines are cached per (GPU, TensorRT) in /engines/<key>/:
  * Jetson with TensorRT 10.3 -> reuse the engines shipped in models/
  * anything else (e.g. a laptop RTX GPU) -> build FP16 engines from models/onnx/
Prints the engine directory on the last line of stdout.
"""
import os
import platform
import shutil
import sys

import tensorrt as trt
import torch

APP = os.environ.get("APP_DIR", "/app")
CACHE = os.environ.get("ENGINE_CACHE", "/engines")
MODELS = {  # engine name -> onnx source
    "yolo26n_fp16.engine": "yolo26n.onnx",
    "twinlitenet_fp16.engine": "twinlitenet.onnx",
    "twinlitenetplus_kct_fp16.engine": "twinlitenetplus_small_kct_640x384.onnx",   # fine-tuned lane network (default); no shipped engine: built here
}


def log(msg):
    print(f"[engines] {msg}", file=sys.stderr, flush=True)


def build(onnx_path, engine_path):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n{errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)  # same as `trtexec --fp16`
    data = builder.build_serialized_network(network, config)
    if data is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path}")
    tmp = engine_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, engine_path)


def main():
    if not torch.cuda.is_available():
        sys.exit("[engines] CUDA GPU not visible in the container (is the nvidia runtime enabled?)")
    name = torch.cuda.get_device_name(0)
    cc = "".join(map(str, torch.cuda.get_device_capability(0)))
    key = "".join(c if c.isalnum() else "_" for c in f"{name}_sm{cc}_trt{trt.__version__}")
    out = os.path.join(CACHE, key)
    os.makedirs(out, exist_ok=True)
    log(f"GPU: {name} (sm_{cc}), TensorRT {trt.__version__} -> {out}")

    for eng, onnx in MODELS.items():
        dst = os.path.join(out, eng)
        if os.path.isfile(dst):
            continue
        shipped = os.path.join(APP, "models", eng)
        if platform.machine() == "aarch64" and trt.__version__.startswith("10.3") and os.path.isfile(shipped):
            log(f"using shipped Jetson engine {eng}")
            shutil.copy2(shipped, dst)
            continue
        log(f"building {eng} from {onnx} (one-time, takes a few minutes)...")
        build(os.path.join(APP, "models", "onnx", onnx), dst)
        log(f"built {eng}")
    print(out)


if __name__ == "__main__":
    main()

"""NVIDIA TensorRT builder and runtime for YOLO26s (RTX 2070 / Jetson Orin).

Key properties:
  - Builds & caches a GPU-specific TensorRT .engine from the bundled ONNX file
    on first startup (keyed by GPU name, SM arch, TensorRT version, precision,
    and workspace limit), because TRT engines are not portable across RTX 2070
    (sm_75) and Jetson Orin (sm_87).
  - Automatically adapts TensorRT workspace size to available GPU VRAM / Jetson
    unified memory so it runs safely on 4 GB / 8 GB / 16 GB+ devices alongside
    Nav2 and VLA policies.
  - Supports both TensorRT 10.x (execute_async_v3) and TensorRT 8.x (JetPack 5,
    execute_async_v2), using PyTorch CUDA tensors or cuda-python / pycuda for
    device memory without forcing pycuda compilation on Jetson.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from household_perception.postprocess import (
    DEFAULT_IGNORE_CLASSES,
    Detection,
    decode_semantic_seg_output,
    decode_yolo_output,
    decode_yolo_seg_output,
    letterbox_preprocess,
    read_onnx_model_info,
)


@dataclass(frozen=True)
class DeviceMemoryInfo:
    name: str
    total_mb: int
    free_mb: int
    is_jetson: bool


def detect_nvidia_device(device_id: int = 0) -> DeviceMemoryInfo:
    """Query NVIDIA GPU name and VRAM (supports discrete RTX and Jetson Orin unified memory)."""
    is_jetson = Path("/etc/nv_tegra_release").exists() or (
        Path("/proc/device-tree/model").exists()
        and "jetson" in Path("/proc/device-tree/model").read_text(errors="ignore").lower()
    )

    # 1. PyTorch CUDA (works on both RTX and Jetson Orin with NVIDIA torch wheels)
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(device_id)
            free_b, total_b = torch.cuda.mem_get_info(device_id)
            return DeviceMemoryInfo(
                name=props.name,
                total_mb=int(total_b // (1024 * 1024)),
                free_mb=int(free_b // (1024 * 1024)),
                is_jetson=is_jetson,
            )
    except Exception:  # noqa: BLE001
        pass

    # 2. nvidia-smi (standard on RTX / x86_64)
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [
                    smi,
                    f"--id={device_id}",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            ).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) == 3:
                return DeviceMemoryInfo(
                    name=parts[0],
                    total_mb=int(float(parts[1])),
                    free_mb=int(float(parts[2])),
                    is_jetson=is_jetson,
                )
        except Exception:  # noqa: BLE001
            pass

    # 3. Jetson unified memory fallback via /proc/meminfo
    if is_jetson and Path("/proc/meminfo").exists():
        total_kb = avail_kb = 0
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        model = Path("/proc/device-tree/model").read_text(errors="ignore").strip("\x00\n ") if Path(
            "/proc/device-tree/model"
        ).exists() else "Jetson"
        return DeviceMemoryInfo(
            name=model,
            total_mb=total_kb // 1024,
            free_mb=avail_kb // 1024,
            is_jetson=True,
        )

    return DeviceMemoryInfo(name="unknown_gpu", total_mb=0, free_mb=0, is_jetson=is_jetson)


def choose_workspace_mb(total_mb: int, free_mb: int = 0, explicit_mb: int = 0) -> int:
    """Select a conservative TensorRT workspace budget in MiB for unknown VRAM devices."""
    if explicit_mb and explicit_mb > 0:
        return max(64, int(explicit_mb))
    budget_mb = free_mb if free_mb > 0 else total_mb
    if budget_mb <= 0:
        return 256  # unknown VRAM -> safest default (fits even 4 GB Orin Nano)
    if budget_mb <= 4500:
        return 256
    if budget_mb <= 9000:
        return 512  # RTX 2070 (8 GB) / Jetson Orin Nano (8 GB)
    return 1024  # Jetson Orin NX 16 GB / AGX Orin / high-VRAM RTX


def default_engine_cache_path(
    onnx_path: str | Path,
    dev_info: DeviceMemoryInfo,
    trt_version: str,
    fp16: bool,
    workspace_mb: int,
    cache_dir: str | Path | None = None,
) -> Path:
    root = Path(cache_dir).expanduser() if cache_dir else Path.home() / ".cache" / "household_perception"
    slug = re.sub(r"[^a-z0-9]+", "_", dev_info.name.lower()).strip("_") or "gpu"
    prec = "fp16" if fp16 else "fp32"
    stem = Path(onnx_path).stem
    return root / f"{stem}_{slug}_trt{trt_version}_{prec}_ws{workspace_mb}mb.engine"


def build_tensorrt_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    fp16: bool = True,
    workspace_mb: int = 0,
    device_id: int = 0,
    verbose: bool = False,
) -> Path:
    """Convert ONNX model to a serialized TensorRT .engine file."""
    onnx_file = Path(onnx_path).expanduser().resolve()
    out_file = Path(engine_path).expanduser().resolve()
    if not onnx_file.is_file():
        raise FileNotFoundError(f"ONNX weights not found: {onnx_file}")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    dev = detect_nvidia_device(device_id)
    ws_mb = choose_workspace_mb(dev.total_mb, dev.free_mb, workspace_mb)

    # Prefer Python TensorRT API; fall back to trtexec CLI if only trtexec is installed.
    try:
        import tensorrt as trt
    except ImportError:
        trtexec = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
        if not Path(trtexec).is_file():
            raise RuntimeError(
                "Neither Python 'tensorrt' nor 'trtexec' is installed. "
                "Install TensorRT on the NVIDIA target (see scripts/install_trt_deps.sh)."
            )
        cmd = [
            trtexec,
            f"--onnx={onnx_file}",
            f"--saveEngine={out_file}",
            f"--memPoolSize=workspace:{ws_mb}MiB",
            f"--device={device_id}",
        ]
        if fp16:
            cmd.append("--fp16")
        subprocess.run(cmd, check=True)
        return out_file

    logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network_flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    elif hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
        # TensorRT 11+: explicit batch is default and weak-typed FP16 builder flags were removed;
        # strongly-typed networks preserve native FP16 precision from yolo26*_fp16.onnx.
        network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_file)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_file}:\n{errors}")

    config = builder.create_builder_config()
    ws_bytes = int(ws_mb) * 1024 * 1024
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws_bytes)
    else:  # TensorRT 8.2 legacy
        config.max_workspace_size = ws_bytes

    if fp16 and hasattr(trt.BuilderFlag, "FP16") and getattr(builder, "platform_has_fast_fp16", True):
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build serialized engine (check VRAM/workspace_mb)")

    tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
    tmp_file.write_bytes(bytes(serialized))
    os.replace(tmp_file, out_file)
    return out_file


class _TorchCudaRunner:
    """Executes a deserialized TensorRT engine using PyTorch CUDA tensors (no pycuda needed)."""

    def __init__(self, engine: Any, device_id: int = 0):
        import tensorrt as trt
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is not available on this device")

        self.trt = trt
        self.torch = torch
        self.device = torch.device(f"cuda:{device_id}")
        self.torch.cuda.set_device(self.device)
        self.engine = engine
        self.context = engine.create_execution_context()
        self.stream = torch.cuda.Stream(device=self.device)
        self.v3 = hasattr(engine, "num_io_tensors")

        self.inputs: list[dict[str, Any]] = []
        self.outputs: list[dict[str, Any]] = []

        if self.v3:
            for idx in range(engine.num_io_tensors):
                name = engine.get_tensor_name(idx)
                shape = tuple(int(d) for d in engine.get_tensor_shape(name))
                np_dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
                tensor = torch.empty(shape, dtype=self._np_to_torch(np_dtype), device=self.device)
                entry = {"name": name, "shape": shape, "dtype": np_dtype, "tensor": tensor}
                if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.inputs.append(entry)
                else:
                    self.outputs.append(entry)
        else:  # TensorRT 8.x bindings API
            self._bindings: list[int] = [0] * engine.num_bindings
            for idx in range(engine.num_bindings):
                name = engine.get_binding_name(idx)
                shape = tuple(int(d) for d in engine.get_binding_shape(idx))
                np_dtype = np.dtype(trt.nptype(engine.get_binding_dtype(idx)))
                tensor = torch.empty(shape, dtype=self._np_to_torch(np_dtype), device=self.device)
                self._bindings[idx] = int(tensor.data_ptr())
                entry = {"name": name, "index": idx, "shape": shape, "dtype": np_dtype, "tensor": tensor}
                if engine.binding_is_input(idx):
                    self.inputs.append(entry)
                else:
                    self.outputs.append(entry)

    def _np_to_torch(self, np_dtype: np.dtype):
        mapping = {
            np.dtype(np.float16): self.torch.float16,
            np.dtype(np.float32): self.torch.float32,
            np.dtype(np.int32): self.torch.int32,
            np.dtype(np.int64): self.torch.int64,
            np.dtype(np.uint8): self.torch.uint8,
        }
        if np_dtype not in mapping:
            raise TypeError(f"Unsupported TRT tensor dtype: {np_dtype}")
        return mapping[np_dtype]

    def infer(self, inp: np.ndarray) -> list[np.ndarray]:
        in_entry = self.inputs[0]
        arr = np.ascontiguousarray(inp, dtype=in_entry["dtype"])
        with self.torch.cuda.stream(self.stream):
            in_entry["tensor"].copy_(self.torch.from_numpy(arr), non_blocking=True)
            if self.v3:
                for e in self.inputs + self.outputs:
                    self.context.set_tensor_address(e["name"], int(e["tensor"].data_ptr()))
                ok = self.context.execute_async_v3(stream_handle=int(self.stream.cuda_stream))
            else:
                ok = self.context.execute_async_v2(
                    bindings=self._bindings, stream_handle=int(self.stream.cuda_stream)
                )
            if not ok:
                raise RuntimeError("TensorRT execute_async failed")
            outs_cpu = [e["tensor"].detach().to("cpu", non_blocking=True) for e in self.outputs]
        self.stream.synchronize()
        return [t.numpy() for t in outs_cpu]


class _CudaPythonRunner:
    """Fallback TensorRT runner using cuda-python (cudart) when PyTorch is not installed."""

    def __init__(self, engine: Any, device_id: int = 0):
        import tensorrt as trt
        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart

        self.trt = trt
        self.cudart = cudart
        self._check(cudart.cudaSetDevice(device_id))
        self.stream = self._check(cudart.cudaStreamCreate())
        self.engine = engine
        self.context = engine.create_execution_context()
        self.v3 = hasattr(engine, "num_io_tensors")
        self.inputs: list[dict[str, Any]] = []
        self.outputs: list[dict[str, Any]] = []
        self._bindings: list[int] = []

        if self.v3:
            for idx in range(engine.num_io_tensors):
                name = engine.get_tensor_name(idx)
                shape = tuple(int(d) for d in engine.get_tensor_shape(name))
                np_dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
                nbytes = int(np.prod(shape)) * np_dtype.itemsize
                dptr = int(self._check(cudart.cudaMalloc(nbytes)))
                host = np.empty(shape, dtype=np_dtype)
                entry = {"name": name, "shape": shape, "dtype": np_dtype, "nbytes": nbytes, "dptr": dptr, "host": host}
                if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.inputs.append(entry)
                else:
                    self.outputs.append(entry)
        else:
            self._bindings = [0] * engine.num_bindings
            for idx in range(engine.num_bindings):
                name = engine.get_binding_name(idx)
                shape = tuple(int(d) for d in engine.get_binding_shape(idx))
                np_dtype = np.dtype(trt.nptype(engine.get_binding_dtype(idx)))
                nbytes = int(np.prod(shape)) * np_dtype.itemsize
                dptr = int(self._check(cudart.cudaMalloc(nbytes)))
                host = np.empty(shape, dtype=np_dtype)
                self._bindings[idx] = dptr
                entry = {"name": name, "shape": shape, "dtype": np_dtype, "nbytes": nbytes, "dptr": dptr, "host": host}
                if engine.binding_is_input(idx):
                    self.inputs.append(entry)
                else:
                    self.outputs.append(entry)

    @staticmethod
    def _check(res: Any) -> Any:
        err = res[0] if isinstance(res, tuple) else res
        if int(err) != 0:
            raise RuntimeError(f"CUDA runtime call failed with error code {err}")
        return res[1] if isinstance(res, tuple) and len(res) > 1 else None

    def infer(self, inp: np.ndarray) -> list[np.ndarray]:
        in_e = self.inputs[0]
        arr = np.ascontiguousarray(inp, dtype=in_e["dtype"])
        self._check(
            self.cudart.cudaMemcpyAsync(
                in_e["dptr"],
                arr.ctypes.data,
                in_e["nbytes"],
                self.cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self.stream,
            )
        )
        if self.v3:
            for e in self.inputs + self.outputs:
                self.context.set_tensor_address(e["name"], e["dptr"])
            ok = self.context.execute_async_v3(stream_handle=int(self.stream))
        else:
            ok = self.context.execute_async_v2(bindings=self._bindings, stream_handle=int(self.stream))
        if not ok:
            raise RuntimeError("TensorRT execute_async failed")
        for out_e in self.outputs:
            self._check(
                self.cudart.cudaMemcpyAsync(
                    out_e["host"].ctypes.data,
                    out_e["dptr"],
                    out_e["nbytes"],
                    self.cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                    self.stream,
                )
            )
        self._check(self.cudart.cudaStreamSynchronize(self.stream))
        return [out_e["host"].copy() for out_e in self.outputs]

    def close(self) -> None:
        for e in self.inputs + self.outputs:
            if e.get("dptr"):
                self.cudart.cudaFree(e["dptr"])
                e["dptr"] = 0
        if self.stream:
            self.cudart.cudaStreamDestroy(self.stream)
            self.stream = None


class YoloTensorRTDetector:
    """High-level YOLO26s detector backed by NVIDIA TensorRT (with optional ORT test fallback)."""

    DEFAULT_CLASS_CONF_THRESHOLDS: dict[str, float] = {"bowl": 0.58}

    def __init__(
        self,
        onnx_path: str | Path,
        engine_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        fp16: bool = True,
        workspace_mb: int = 0,
        device_id: int = 0,
        conf_threshold: float = 0.75,
        iou_threshold: float = 0.45,
        class_names: dict[int, str] | list[str] | None = None,
        ignore_classes: tuple[str, ...] | list[str] | set[str] | None = DEFAULT_IGNORE_CLASSES,
        class_conf_thresholds: dict[str, float] | None = None,
        backend: str = "tensorrt",
        verbose: bool = False,
    ):
        self.onnx_path = Path(onnx_path).expanduser().resolve()
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"YOLO ONNX weights not found: {self.onnx_path}")

        self.conf_threshold = float(conf_threshold)
        self.class_conf_thresholds = (
            dict(self.DEFAULT_CLASS_CONF_THRESHOLDS)
            if class_conf_thresholds is None
            else {str(k): float(v) for k, v in class_conf_thresholds.items()}
        )
        self.iou_threshold = float(iou_threshold)
        self.device_id = int(device_id)
        self.fp16 = bool(fp16)

        model_info = read_onnx_model_info(self.onnx_path)
        if class_names is None:
            self.class_names = model_info["names"] or {
                0: "can",
                1: "bowl",
                2: "cup",
                3: "trash_bin",
                4: "sink",
                5: "other_vessel",
            }
        elif isinstance(class_names, dict):
            self.class_names = {int(k): str(v) for k, v in class_names.items()}
        else:
            self.class_names = {i: str(v) for i, v in enumerate(class_names)}

        self.ignore_classes: tuple[str, ...] = tuple(
            str(c).strip() for c in (ignore_classes or ()) if str(c).strip()
        )
        ignored_lower = {c.lower() for c in self.ignore_classes}
        self.active_class_names: dict[int, str] = {
            cid: name for cid, name in self.class_names.items() if name.strip().lower() not in ignored_lower
        }

        in_shape = model_info["inputs"][0]["shape"] if model_info["inputs"] else [1, 3, 640, 640]
        self.input_hw = (int(in_shape[2]), int(in_shape[3]))
        self.input_dtype: np.dtype = np.dtype(
            model_info["inputs"][0]["dtype"] if model_info["inputs"] else np.float16
        )

        self.model_label = self.onnx_path.stem
        out_specs = model_info.get("outputs", [])
        if len(out_specs) >= 2 and any(len(o.get("shape", [])) == 4 for o in out_specs):
            self.task = "segment"
        elif len(out_specs) == 1 and len(out_specs[0].get("shape", [])) == 4:
            self.task = "semantic_segment"
        else:
            self.task = str(model_info.get("metadata", {}).get("task", "detect"))

        self.device_info = detect_nvidia_device(device_id)
        self.workspace_mb = choose_workspace_mb(self.device_info.total_mb, self.device_info.free_mb, workspace_mb)
        self.engine_path: Path | None = None
        self.backend_name = ""
        self._runner: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str = ""

        if backend == "auto":
            try:
                import tensorrt  # noqa: F401

                backend = "tensorrt"
            except ImportError:
                backend = "onnxruntime"

        if backend == "tensorrt":
            self._init_tensorrt(engine_path, cache_dir, verbose)
        elif backend == "onnxruntime":
            self._init_onnxruntime()
        else:
            raise ValueError(f"Unsupported backend '{backend}' (use tensorrt | onnxruntime | auto)")

    def _init_tensorrt(
        self,
        engine_path: str | Path | None,
        cache_dir: str | Path | None,
        verbose: bool,
    ) -> None:
        import tensorrt as trt

        target_engine = (
            Path(engine_path).expanduser().resolve()
            if engine_path
            else default_engine_cache_path(
                self.onnx_path, self.device_info, trt.__version__, self.fp16, self.workspace_mb, cache_dir
            )
        )
        if not target_engine.is_file():
            build_tensorrt_engine(
                onnx_path=self.onnx_path,
                engine_path=target_engine,
                fp16=self.fp16,
                workspace_mb=self.workspace_mb,
                device_id=self.device_id,
                verbose=verbose,
            )
        self.engine_path = target_engine

        logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(target_engine.read_bytes())
        if engine is None:
            raise RuntimeError(
                f"Failed to deserialize TensorRT engine {target_engine}. "
                "Delete the cached file if you upgraded TensorRT or changed GPU."
            )

        try:
            self._runner = _TorchCudaRunner(engine, device_id=self.device_id)
            mem_backend = "torch-cuda"
        except Exception:  # noqa: BLE001
            self._runner = _CudaPythonRunner(engine, device_id=self.device_id)
            mem_backend = "cuda-python"

        in_shape = self._runner.inputs[0]["shape"]
        self.input_hw = (int(in_shape[2]), int(in_shape[3]))
        self.input_dtype = np.dtype(self._runner.inputs[0]["dtype"])
        self.backend_name = f"TensorRT {trt.__version__} ({mem_backend}, {'FP16' if self.fp16 else 'FP32'})"

    def _init_onnxruntime(self) -> None:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:  # noqa: BLE001
                pass

        # Pure ONNX Runtime: use CUDA or CPU execution providers without invoking TensorRT EP.
        avail = ort.get_available_providers()
        providers: list[Any] = []
        if "CUDAExecutionProvider" in avail:
            providers.append(("CUDAExecutionProvider", {"device_id": int(self.device_id)}))
        if "CPUExecutionProvider" in avail or not providers:
            providers.append("CPUExecutionProvider")

        self._ort_session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        inp = self._ort_session.get_inputs()[0]
        self._ort_input_name = inp.name
        self.input_hw = (int(inp.shape[2]), int(inp.shape[3]))
        self.input_dtype = np.dtype(np.float16 if "float16" in inp.type else np.float32)
        active = self._ort_session.get_providers()[0]
        self.backend_name = f"ONNXRuntime ({active})"

    def warmup(self, runs: int = 3) -> None:
        dummy = np.zeros((1, 3, self.input_hw[0], self.input_hw[1]), dtype=self.input_dtype)
        for _ in range(max(1, runs)):
            self._infer_raw(dummy)

    def _infer_raw(self, tensor: np.ndarray) -> list[np.ndarray]:
        if self._runner is not None:
            return self._runner.infer(tensor)
        return list(self._ort_session.run(None, {self._ort_input_name: tensor}))

    def predict(
        self,
        bgr: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> list[Detection]:
        tensor, meta = letterbox_preprocess(bgr, input_hw=self.input_hw, dtype=self.input_dtype)
        outputs = self._infer_raw(tensor)
        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        iou = self.iou_threshold if iou_threshold is None else float(iou_threshold)

        if len(outputs) >= 2:
            protos = next((o for o in outputs if o.ndim == 4), None)
            preds = next((o for o in outputs if o.ndim in (2, 3)), None)
            if preds is not None and protos is not None:
                return decode_yolo_seg_output(
                    preds,
                    protos,
                    meta=meta,
                    class_names=self.class_names,
                    conf_threshold=conf,
                    iou_threshold=iou,
                    ignore_classes=self.ignore_classes,
                    class_conf_thresholds=self.class_conf_thresholds,
                )
        if len(outputs) == 1 and outputs[0].ndim == 4:
            return decode_semantic_seg_output(
                outputs[0],
                meta=meta,
                class_names=self.class_names,
                conf_threshold=conf,
                ignore_classes=self.ignore_classes,
            )
        return decode_yolo_output(
            outputs[0],
            meta=meta,
            class_names=self.class_names,
            conf_threshold=conf,
            iou_threshold=iou,
            ignore_classes=self.ignore_classes,
            class_conf_thresholds=self.class_conf_thresholds,
        )

    def close(self) -> None:
        if self._runner is not None and hasattr(self._runner, "close"):
            self._runner.close()


def default_weights_path() -> Path:
    """Locate bundled default weights (yolo11m_seg_6class_v5_aux_fp16.onnx) in ROS 2 share dir or source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory

        cand = Path(get_package_share_directory("household_perception")) / "weights" / "yolo11m_seg_6class_v5_aux_fp16.onnx"
        if cand.is_file():
            return cand
    except Exception:  # noqa: BLE001
        pass
    return Path(__file__).resolve().parents[1] / "weights" / "yolo11m_seg_6class_v5_aux_fp16.onnx"


def cli_build(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Pre-build a TensorRT .engine from yolo11m_seg_6class_v5_aux_fp16.onnx on an NVIDIA GPU (RTX / Jetson Orin)."
    )
    parser.add_argument("--onnx", type=Path, default=default_weights_path(), help="Path to ONNX weights.")
    parser.add_argument("--engine", type=Path, default=None, help="Output .engine path (default: auto cache path).")
    parser.add_argument("--workspace-mb", type=int, default=0, help="TensorRT workspace MiB (0 = auto by VRAM).")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ID.")
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 flag (use FP32).")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    dev = detect_nvidia_device(args.device)
    ws_mb = choose_workspace_mb(dev.total_mb, dev.free_mb, args.workspace_mb)
    try:
        import tensorrt as trt

        trt_ver = trt.__version__
    except ImportError:
        trt_ver = "cli"

    engine_out = args.engine or default_engine_cache_path(
        args.onnx, dev, trt_ver, not args.fp32, ws_mb
    )
    print(f"Device:    {dev.name} (total={dev.total_mb} MiB, free={dev.free_mb} MiB, jetson={dev.is_jetson})")
    print(f"ONNX:      {args.onnx}")
    print(f"Engine:    {engine_out}")
    print(f"Precision: {'FP32' if args.fp32 else 'FP16'} | Workspace: {ws_mb} MiB")

    t0 = time.perf_counter()
    built = build_tensorrt_engine(
        onnx_path=args.onnx,
        engine_path=engine_out,
        fp16=not args.fp32,
        workspace_mb=ws_mb,
        device_id=args.device,
        verbose=args.verbose,
    )
    print(f"Built {built} ({built.stat().st_size / (1024 * 1024):.1f} MiB) in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    cli_build(sys.argv[1:])

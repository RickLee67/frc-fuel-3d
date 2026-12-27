"""Run the ONNX models.

With OpenVINO installed they run on the Intel GPU, or on the CPU if there is none. Otherwise they run on whatever ONNX
Runtime can use: CUDA, then DirectML, then the CPU.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parent.parent / "models"


class Network:
    """One model. The input size may vary; the first call with a new size is slower, since it has to be prepared."""

    def __init__(self, path: Path, name: str):
        if not Path(path).is_file():
            raise FileNotFoundError(f"the {name} model is missing: {path}")
        try:
            import openvino
        except ImportError:
            self._backend = _OnnxRuntime(path)
        else:
            self._backend = _OpenVino(openvino, path)

    @property
    def device(self) -> str:
        return self._backend.device

    def start(self, batch: np.ndarray) -> Callable[[], np.ndarray]:
        """Start one batch and return a function that waits for it and gives the first output.

        Only OpenVINO works in the background. ONNX Runtime has already finished when this returns.
        """
        return self._backend.start(batch)


class _OpenVino:
    def __init__(self, openvino, path: Path):
        self._core = openvino.Core()
        self._model = self._core.read_model(path)
        self._place = "GPU" if "GPU" in self._core.available_devices else "CPU"
        self._compiled: dict[tuple[int, ...], object] = {}       # input shape -> compiled model
        self._idle: dict[tuple[int, ...], list] = {}             # input shape -> finished requests that can be reused

    @property
    def device(self) -> str:
        return f"OpenVINO {self._core.get_property(self._place, 'FULL_DEVICE_NAME')}"

    def _compile(self):
        try:
            return self._core.compile_model(self._model, self._place, {"PERFORMANCE_HINT": "LATENCY"})
        # GPU driver too old or not enough memory: use the CPU, slower but it still works
        except RuntimeError:
            if self._place == "CPU":
                raise
            self._place = "CPU"
            return self._compile()

    def start(self, batch: np.ndarray) -> Callable[[], np.ndarray]:
        shape = batch.shape
        if shape not in self._compiled:
            self._model.reshape(list(shape))
            self._compiled[shape] = self._compile()
            self._idle[shape] = []
        request = self._idle[shape].pop() if self._idle[shape] else self._compiled[shape].create_infer_request()
        request.start_async({0: batch}, share_inputs=False)

        def wait() -> np.ndarray:
            request.wait()
            output = request.get_output_tensor().data.copy()
            self._idle[shape].append(request)
            return output

        return wait


class _OnnxRuntime:
    def __init__(self, path: Path):
        import onnxruntime

        wanted = ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
        usable = [name for name in wanted if name in onnxruntime.get_available_providers()]
        self._session = onnxruntime.InferenceSession(str(path), providers=usable)
        self.device = f"ONNX Runtime {self._session.get_providers()[0].removesuffix('ExecutionProvider')}"
        self._input = self._session.get_inputs()[0].name

    def start(self, batch: np.ndarray) -> Callable[[], np.ndarray]:
        output = self._session.run(None, {self._input: batch})[0]
        return lambda: output

"""CUDA-shaped runtime adapter for Intent-generated Python kernels.

This adapter reuses the installed Intent runtime through ``intentdsl``. It is
intentionally small and explicit. It does not emulate a device when the
selected backend is unavailable and it does not claim to provide driver or
firmware functionality.
"""
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
import uuid

from .artifacts import ArtifactError, read_artifact


class RuntimeUnavailable(RuntimeError):
    """The selected backend runtime is not installed or cannot load the module."""


def _load_python_module(path):
    source = Path(path).resolve()
    if not source.is_file():
        raise RuntimeUnavailable(f"IntentDSL artifact does not exist: {source}")
    name = "_intentlift_runtime_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, source)
    if spec is None or spec.loader is None:
        raise RuntimeUnavailable(f"cannot create a loader for IntentDSL artifact: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(name, None)
        raise RuntimeUnavailable(f"IntentDSL module loading failed: {type(exc).__name__}: {exc}") from exc
    return module


@dataclass
class LoadedModule:
    artifact: object
    module: object
    kernels: dict

    def launch(self, entry, *args, **kwargs):
        kernel = self.kernels.get(entry)
        if kernel is None:
            raise RuntimeUnavailable(f"kernel entry is not present in artifact: {entry}")
        backend = kwargs.pop("backend", self.artifact.backend)
        try:
            return kernel(*args, backend=backend, **kwargs)
        except TypeError:
            return kernel(*args, **kwargs)


class IntentRuntime:
    """Load and launch IntentDSL artifacts through the installed Intent runtime."""

    def load(self, artifact_path, *, backend=None):
        try:
            artifact = read_artifact(artifact_path)
        except ArtifactError as exc:
            raise RuntimeUnavailable(str(exc)) from exc
        if backend:
            artifact = type(artifact)(artifact.backend if backend is None else backend,
                                     artifact.kind, artifact.path, artifact.entrypoints,
                                     artifact.runtime)
        if artifact.kind != "intentdsl":
            raise RuntimeUnavailable(
                f"runtime adapter for artifact kind {artifact.kind!r} is not installed")
        try:
            import intentdsl
            definition_type = intentdsl.Definition
        except (ImportError, AttributeError) as exc:
            raise RuntimeUnavailable(
                "the IntentDSL runtime is not installed. Install the selected Intent backend first") from exc
        module = _load_python_module(artifact.path)
        kernels = {name: value for name, value in vars(module).items()
                   if isinstance(value, definition_type)}
        if artifact.entrypoints:
            missing = sorted(set(artifact.entrypoints) - kernels.keys())
            if missing:
                raise RuntimeUnavailable(f"artifact manifest lists missing kernel entries: {missing}")
        if not kernels:
            raise RuntimeUnavailable(f"IntentDSL artifact has no @I.kernel definitions: {artifact.path}")
        return LoadedModule(artifact, module, kernels)


class CudaCompatibilityRuntime:
    """Small CUDA-shaped API facade backed by PyTorch and Intent modules."""

    def __init__(self, *, backend="triton"):
        self.backend = backend
        self._modules = IntentRuntime()

    def load_module(self, artifact):
        return self._modules.load(artifact, backend=self.backend)

    def cudaMalloc(self, nbytes, *, device=None):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeUnavailable("PyTorch is required for CUDA compatibility memory allocation") from exc
        if not torch.cuda.is_available():
            raise RuntimeUnavailable("CUDA-compatible device runtime is unavailable")
        return torch.empty((int(nbytes),), dtype=torch.uint8, device=device or "cuda")

    def cudaFree(self, allocation):
        del allocation

    def cudaMemcpy(self, destination, source):
        destination.copy_(source)
        return destination

    def cudaMemcpyAsync(self, destination, source, stream=None):
        destination.copy_(source, non_blocking=True)
        return destination

    def cudaStreamSynchronize(self, stream=None):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeUnavailable("PyTorch is required for stream synchronization") from exc
        if stream is not None and hasattr(stream, "synchronize"):
            stream.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
        else:
            raise RuntimeUnavailable("CUDA-compatible device runtime is unavailable")

    def cudaGetLastError(self):
        return None


def describe(artifact_path):
    artifact = read_artifact(artifact_path)
    return artifact.manifest()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Inspect an Intentlift runtime artifact")
    parser.add_argument("artifact")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(describe(args.artifact), ensure_ascii=False, indent=2))
        return 0
    except (ArtifactError, RuntimeUnavailable) as exc:
        print(json.dumps({"ok": False, "kind": "runtime_backend_unavailable",
                          "message": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

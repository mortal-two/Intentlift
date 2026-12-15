"""Discover extension components and execute their checked compilation pipeline."""
import importlib
import json
from pathlib import Path
import sys
from traceback import walk_tb
from types import ModuleType
from uuid import uuid4
from .errors import LiftError, require
from .registry import Registry


CUDA_FRONTEND = {"name": "cuda.parse", "consumes": "cuda_request",
                 "produces": "cuda_ast", "component": "core/cuda_input.py"}


def load_registry(extension_root):
    root = Path(extension_root).resolve()
    # A candidate imports its own helper modules, never the official copies.
    namespace = "_intentlift_components_" + uuid4().hex
    package = ModuleType(namespace)
    package.__path__ = [str(root)]
    sys.modules[namespace] = package
    registry = Registry()
    for path in sorted(root.glob("*.py")):
        require(path.resolve().parent == root and not path.is_symlink(), "extension symlink forbidden", "extension_invalid")
    for path in sorted(root.glob("*.py")):
        if path.name.startswith("_"):
            continue
        module = importlib.import_module("." + path.stem, namespace)
        register = getattr(module, "register", None)
        require(callable(register), "extension component must provide register(registry)",
                "extension_invalid", stage="extensions.load", component=path.name,
                diagnostic_code="missing_extension_registration")
        registry.owner = path.name
        register(registry)
    registry.owner = None
    pipeline = json.loads((root / "pipeline.json").read_text())
    require(isinstance(pipeline, list) and len(pipeline) > 1 and all(isinstance(x, str) for x in pipeline)
            and pipeline[0] == CUDA_FRONTEND["name"] and CUDA_FRONTEND["name"] not in registry.stages,
            "pipeline must start with the protected CUDA frontend", "extension_invalid")
    registry.plan(pipeline[1:])
    return registry, pipeline


def compile_request(parsed, extension_root):
    registry, pipeline = load_registry(extension_root)
    try:
        dsl = registry.execute(pipeline[1:], parsed, parsed["contract"])
    except Exception as exc:
        error = exc if isinstance(exc, LiftError) else LiftError(
            "extension_invalid", f"{type(exc).__name__}: {exc}")
        error.details["compiler_route"] = registry.route
        if registry.route_truncated:
            error.details["compiler_route_truncated"] = True
        root = Path(extension_root).resolve()
        checks = []
        for frame, line in walk_tb(exc.__traceback__):
            file = Path(frame.f_code.co_filename)
            if file.parent == root:
                checks.append({"component": file.name, "function": frame.f_code.co_name, "line": line})
        if checks:
            error.details["checks"] = checks[-2:]
        if error is exc:
            raise
        raise error from exc
    return {"dsl": dsl, "compiler_route": registry.route,
            **({"compiler_route_truncated": True} if registry.route_truncated else {})}

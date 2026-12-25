"""Installable nvcc-compatible routing entry for the Intentlift toolchain.

The wrapper deliberately keeps the real CUDA compiler as the safe default. An
Intentlift route needs an explicit contract, supplied with ``--intentlift-contract``
or by a sidecar named ``kernel.intent.json`` next to the CUDA source. This
prevents an unvalidated source file from being mistaken for a machine-learning
kernel and prevents the wrapper from fabricating a binary artifact that a
selected backend cannot produce.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from .artifacts import Artifact


WRAPPER_OPTIONS = {
    "--intentlift-contract",
    "--intentlift-backend",
    "--intentlift-agent-backend",
    "--intentlift-model",
    "--intentlift-output",
    "--intentlift-force",
    "--intentlift-no-fallback",
    "--intentlift-real-nvcc",
}


def _sources(args):
    return [Path(arg).resolve() for arg in args if not arg.startswith("-")
            and Path(arg).suffix.lower() in {".cu", ".cuh"}]


def _output(args):
    for index, arg in enumerate(args):
        if arg in {"-o", "--output-file"} and index + 1 < len(args):
            return Path(args[index + 1]).resolve()
        if arg.startswith("--output-file="):
            return Path(arg.split("=", 1)[1]).resolve()
    return None


def _sidecar(source):
    candidates = [source.with_suffix(".intent.json"), Path(str(source) + ".intent.json")]
    root = os.environ.get("INTENTLIFT_CONTRACT_DIR", "").strip()
    if root:
        candidates.append(Path(root).expanduser().resolve() / (source.stem + ".intent.json"))
    return next((path for path in candidates if path.is_file()), None)


def _real_nvcc(explicit=None):
    selected = explicit or os.environ.get("INTENTLIFT_REAL_NVCC")
    if selected:
        path = Path(selected).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        raise RuntimeError(f"configured real nvcc is not executable: {path}")
    for candidate in ("/usr/local/cuda/bin/nvcc", shutil.which("nvcc")):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("real nvcc was not found. Set INTENTLIFT_REAL_NVCC or install CUDA nvcc")


def _forward(args, explicit=None):
    return subprocess.run([_real_nvcc(explicit), *args]).returncode


def _contract_for(args, explicit):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError(f"Intentlift contract does not exist: {path}")
        return path
    sources = _sources(args)
    if len(sources) == 1:
        return _sidecar(sources[0])
    return None


def _route(contract, output, backend, agent_backend, model, force):
    command = [sys.executable, "-m", "intentlift.cli", "run",
               "--contract", str(contract), "--dsl-backend", backend,
               "--agent-backend", agent_backend]
    if model:
        command.extend(("--model", model))
    manifest_output = output if output and output.suffix == ".json" else None
    dsl_output = output.with_suffix(".intent.py") if manifest_output else output
    temporary_path = None
    if dsl_output and dsl_output.suffix in {".py", ".intent", ".intent.py"}:
        dsl_output.parent.mkdir(parents=True, exist_ok=True)
        command.extend(("--output", str(dsl_output)))
    else:
        temporary = tempfile.NamedTemporaryFile(prefix="intentlift-wrapper-",
                                                 suffix=".intent.py", delete=False)
        temporary.close()
        temporary_path = Path(temporary.name)
        command.extend(("--output", str(temporary_path)))
    try:
        result = subprocess.run(command, text=True, capture_output=True)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    stream = result.stdout if result.stdout.strip() else result.stderr
    try:
        report = json.loads(stream)
    except json.JSONDecodeError:
        report = {"ok": False, "kind": "wrapper_failure",
                  "message": stream[-2000:] or "Intentlift returned no report"}
    if report.get("ok") and manifest_output:
        artifact = Artifact(backend=backend, kind="intentdsl", path=dsl_output,
                            entrypoints=tuple(report.get("entrypoints", ())))
        artifact.write_manifest(manifest_output)
        return 0
    if report.get("ok") and dsl_output and dsl_output.suffix in {".py", ".intent", ".intent.py"}:
        return 0
    if report.get("ok"):
        report = {"ok": False, "kind": "backend_artifact_unavailable",
                  "message": "Intentlift produced IntentDSL, but the selected backend did not produce the binary artifact requested by nvcc",
                  "details": {"requested_output": str(output) if output else None,
                              "backend": backend, "intermediate": "IntentDSL"}}
    print(json.dumps(report, ensure_ascii=False), file=sys.stderr)
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--intentlift-contract")
    parser.add_argument("--intentlift-backend", default="triton")
    parser.add_argument("--intentlift-agent-backend", default="api")
    parser.add_argument("--intentlift-model")
    parser.add_argument("--intentlift-output")
    parser.add_argument("--intentlift-force", action="store_true")
    parser.add_argument("--intentlift-no-fallback", action="store_true")
    parser.add_argument("--intentlift-real-nvcc")
    known, remaining = parser.parse_known_args(argv)
    explicit_output = Path(known.intentlift_output).resolve() if known.intentlift_output else _output(remaining)
    contract = _contract_for(remaining, known.intentlift_contract)
    if contract is None:
        if known.intentlift_force or known.intentlift_no_fallback:
            print(json.dumps({"ok": False, "kind": "contract_required",
                              "message": "Intentlift routing requires --intentlift-contract or a kernel.intent.json sidecar",
                              "details": {"sources": [str(p) for p in _sources(remaining)]}}, ensure_ascii=False),
                  file=sys.stderr)
            return 2
        try:
            return _forward(remaining, known.intentlift_real_nvcc)
        except RuntimeError as exc:
            print(json.dumps({"ok": False, "kind": "configuration_failure", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 2
    try:
        return _route(contract, explicit_output, known.intentlift_backend,
                      known.intentlift_agent_backend, known.intentlift_model,
                      known.intentlift_force)
    except (OSError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "kind": "wrapper_failure", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

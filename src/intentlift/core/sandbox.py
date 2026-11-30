"""Run extension code without write access to host repositories or network."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .errors import LiftError
from .extension_tree import extension_lock, fingerprint


PACKAGE = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PACKAGE.parent
ROOT = SOURCE_ROOT.parent if (SOURCE_ROOT.parent / 'pyproject.toml').is_file() else PACKAGE
EXTENSIONS = PACKAGE / 'extensions'
KNOWLEDGE = PACKAGE / 'knowledge'
VALIDATION = PACKAGE / 'validation'
REFERENCE_PROJECTS = tuple(Path.home() / name for name in ('Intent', 'compilerinfra', 'CompilerInfra-lift', 'lift-bench'))
CODE_ROOTS = (ROOT, Path.home() / 'Intentlift', *REFERENCE_PROJECTS)


def compiler_worker(request):
    if not shutil.which("bwrap"):
        raise LiftError("infrastructure_failure", "bubblewrap required; no unsafe fallback")
    command = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev",
               "--proc", "/proc", "--tmpfs", str(Path('/tmp').resolve()),
               "--unshare-net", "--unshare-pid", "--cap-drop", "ALL",
               "--die-with-parent", "--new-session", "--clearenv"]
    # Host temporary inputs would otherwise be hidden by the private /tmp.
    temporary_root = Path('/tmp').resolve()
    inputs = [sys.prefix, SOURCE_ROOT, request.get('extension_root'), request.get('source'),
              *request.get('include_dirs', []), *request.get('force_includes', [])]
    for name in dict.fromkeys(value for value in inputs if value):
        path = Path(name).resolve(strict=True)
        if path != temporary_root and path.is_relative_to(temporary_root):
            command += ['--ro-bind', str(path), str(path)]
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp",
           "PYTHONPATH": str(SOURCE_ROOT), "PYTHONDONTWRITEBYTECODE": "1",
           "TMPDIR": "/tmp", "LANG": "C.UTF-8"}
    for name, value in env.items():
        command += ["--setenv", name, value]
    command += [sys.executable, "-m", "intentlift.core.worker"]
    extension_root = Path(request['extension_root']).resolve(strict=True)
    with extension_lock(extension_root):
        compiled_from = fingerprint(extension_root)
        completed = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True)
    if completed.returncode:
        raise LiftError("infrastructure_failure", "compiler sandbox failed", diagnostic=completed.stderr[-2000:])
    try:
        result = json.loads(completed.stdout)
        return {**result, 'compiler_sha256': compiled_from}
    except ValueError as exc:
        raise LiftError("extension_invalid", "compiler worker did not return valid JSON") from exc

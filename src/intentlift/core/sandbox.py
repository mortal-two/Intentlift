"""Run extension code without write access to host repositories or network."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .cuda_diagnostics import add_declarations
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


def run_worker(request, inputs):
    if not shutil.which("bwrap"):
        raise LiftError("infrastructure_failure", "bubblewrap required; no unsafe fallback")
    command = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev",
               "--proc", "/proc", "--tmpfs", str(Path('/tmp').resolve()),
               "--unshare-net", "--unshare-pid", "--cap-drop", "ALL",
               "--die-with-parent", "--new-session", "--clearenv"]
    # Host temporary inputs would otherwise be hidden by the private /tmp.
    temporary_root = Path('/tmp').resolve()
    for name in dict.fromkeys([sys.prefix, SOURCE_ROOT, *inputs]):
        path = Path(name).resolve(strict=True)
        if path != temporary_root and path.is_relative_to(temporary_root):
            command += ['--ro-bind', str(path), str(path)]
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp",
           "PYTHONPATH": str(SOURCE_ROOT), "PYTHONDONTWRITEBYTECODE": "1",
           "TMPDIR": "/tmp", "LANG": "C.UTF-8"}
    for name, value in env.items():
        command += ["--setenv", name, value]
    command += [sys.executable, "-m", "intentlift.core.worker"]
    completed = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True)
    if completed.returncode:
        raise LiftError("infrastructure_failure", "compiler sandbox failed", diagnostic=completed.stderr[-2000:])
    try:
        return json.loads(completed.stdout)
    except ValueError as exc:
        raise LiftError("extension_invalid", "compiler worker did not return valid JSON") from exc


def compiler_worker(request, *, diagnose_source=False):
    extension_root = Path(request['extension_root']).resolve(strict=True)
    destination = {'extension_root': str(extension_root)}
    with extension_lock(extension_root):
        compiled_from = fingerprint(extension_root)
        if request.get('action') == 'inspect':
            result = run_worker({'action': 'inspect', **destination}, [extension_root])
        elif request.get('action') in {'discover', 'ingest'}:
            frontend = {key: request[key] for key in ('source', 'clang', 'cuda_path', 'arch', 'include_dirs')}
            for key in ('entry', 'cxx_standard', 'defines'):
                if key in request:
                    frontend[key] = request[key]
            result = run_worker({'action': request['action'], 'input': frontend, **destination},
                                [extension_root, Path(frontend['source']).parent, frontend['source'],
                                 frontend['clang'], *frontend['include_dirs']])
        elif request.get('action') == 'batch_ingest':
            frontend = {key: request[key] for key in ('source_root', 'clang', 'cuda_path', 'arch', 'include_dirs')}
            frontend.update({key: request[key] for key in ('patterns', 'max_files', 'cxx_standard', 'defines')
                             if key in request})
            result = run_worker({'action': 'batch_ingest', 'input': frontend, **destination},
                                [extension_root, frontend['source_root'], frontend['clang'],
                                 *frontend['include_dirs']])
        else:
            frontend = {key: request[key] for key in ('source', 'source_sha256', 'entry', 'clang',
                        'cuda_path', 'arch', 'include_dirs', 'grid', 'block', 'shared_mem', 'parameters')}
            frontend['force_includes'] = request.get('force_includes', [])
            frontend['cxx_standard'] = request.get('cxx_standard', 'c++17')
            frontend['defines'] = request.get('defines', [])
            if 'entry_symbol' in request:
                frontend['entry_symbol'] = request['entry_symbol']
            inputs = [extension_root, Path(frontend['source']).parent, frontend['source'], frontend['clang'],
                      *frontend['include_dirs'], *frontend['force_includes']]
            if 'nvcc' in request:
                nvcc = shutil.which(request['nvcc'])
                frontend['nvcc'] = str(Path(nvcc).resolve()) if nvcc else request['nvcc']
                if nvcc:
                    inputs.append(nvcc)
            if request.get('action') == 'cuda_dependencies':
                return run_worker({'action': 'cuda_dependencies', 'input': frontend}, inputs)
            parsed = run_worker({'action': 'parse', 'input': frontend, **destination}, inputs)
            if request.get('action') == 'source_ast':
                return parsed
            result = (run_worker({'parsed': parsed['parsed'], **destination}, [extension_root])
                      if parsed.get('ok') else parsed)
            if parsed.get('ok') and not result.get('ok'):
                details = result.setdefault('details', {})
                add_declarations(details, parsed['parsed'], parsed['source_locations'])
                if diagnose_source and result.get('kind') in {'capability_missing', 'extension_invalid'}:
                    from ..agents.source_ast import describe_structure

                    details['input_structure'] = describe_structure(parsed['parsed'])
    return {**result, 'compiler_sha256': compiled_from}

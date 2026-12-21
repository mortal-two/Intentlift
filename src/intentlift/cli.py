import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from .agents.config import BACKENDS, catalog
from .agents.context import prepare_request
from .agents.retry import run_with_retries
from .core.errors import LiftError, require
from .core.sandbox import CODE_ROOTS, EXTENSIONS, compiler_worker
from .validation.runtime import RuntimeValidator, add_input_arguments


def main():
    parser = argparse.ArgumentParser(description='Compile CUDA to IntentDSL; validate every completed run independently')
    parser.add_argument('action', choices=['run', 'describe', 'discover', 'ingest', 'batch-ingest',
                                           'validate', 'inspect', 'agents'])
    add_input_arguments(parser)
    parser.add_argument('--source', help='CUDA source file for discover or ingest')
    parser.add_argument('--source-root', help='Directory of CUDA sources for batch-ingest')
    parser.add_argument('--pattern', action='append', dest='patterns',
                        help='Source glob for batch-ingest, repeatable')
    parser.add_argument('--max-files', type=int, help='Maximum files for batch-ingest')
    parser.add_argument('--manifest-output', help='Write ingest JSON to this explicit path')
    parser.add_argument('--entry', help='Optional CUDA entry name filter for discover or ingest')
    parser.add_argument('--include-dir', action='append', default=[], help='CUDA include directory for discover')
    parser.add_argument('--define', action='append', dest='defines', default=[],
                        help='Preprocessor definition for CUDA discovery or intake')
    parser.add_argument('--std', dest='cxx_standard', default='c++17',
                        help='CUDA C++ language standard for discovery or intake')
    parser.add_argument('--arch', default='sm_80', help='CUDA device architecture for discover')
    parser.add_argument('--clang', default=shutil.which('clang++'))
    parser.add_argument('--cuda-path', default='/usr/local/cuda-12.8')
    parser.add_argument('--nvcc', default='/usr/local/cuda/bin/nvcc')
    parser.add_argument('--dsl-backend', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--model', help='Override the selected backend model configuration')
    parser.add_argument('--agent-backend', choices=tuple(BACKENDS), default='api')
    parser.add_argument('--stop-on-agent-api-failure', action='store_true',
                        help='Return to the caller on the first reported Agent API failure')
    parser.add_argument('--run-root', help='Optional parent for temporary work; each run is removed on completion')
    parser.add_argument('--output', help='Explicit destination for the validated IntentDSL deliverable')
    parser.add_argument('--dsl', help='IntentDSL file to check with the validate action')
    args = parser.parse_args()
    work = None
    temporary = None
    agent_status = {}
    try:
        if args.action == 'inspect':
            result = compiler_worker({'action': 'inspect', 'extension_root': str(EXTENSIONS)})
        elif args.action == 'run' and args.source and not args.contract:
            require(Path(args.source).is_file(), 'run --source requires an existing CUDA source file',
                    'input_invalid')
            require(args.clang, 'Clang is required for CUDA intake', 'configuration_failure')
            includes = [Path(path).resolve() for path in args.include_dir]
            if args.tilelang_root:
                root = Path(args.tilelang_root).resolve()
                includes.extend((root / 'src', root / '3rdparty/cutlass/include'))
            require(all(path.is_dir() for path in includes), 'CUDA include directory does not exist',
                    'configuration_failure')
            result = compiler_worker({'action': 'ingest', 'extension_root': str(EXTENSIONS),
                                      'source': str(Path(args.source).resolve()), 'clang': args.clang,
                                      'cuda_path': args.cuda_path, 'arch': args.arch,
                                      'include_dirs': [str(path) for path in includes],
                                      'defines': args.defines, 'cxx_standard': args.cxx_standard,
                                      **({'entry': args.entry} if args.entry else {})})
        elif args.action in {'discover', 'ingest'}:
            require(args.source and Path(args.source).is_file(),
                    f'{args.action} requires an existing --source file',
                    'input_invalid')
            require(args.clang, 'Clang is required for CUDA discovery', 'configuration_failure')
            includes = [Path(path).resolve() for path in args.include_dir]
            if args.tilelang_root:
                root = Path(args.tilelang_root).resolve()
                includes.extend((root / 'src', root / '3rdparty/cutlass/include'))
            require(all(path.is_dir() for path in includes), 'CUDA include directory does not exist',
                    'configuration_failure')
            result = compiler_worker({'action': args.action, 'extension_root': str(EXTENSIONS),
                                      'source': str(Path(args.source).resolve()), 'clang': args.clang,
                                      'cuda_path': args.cuda_path, 'arch': args.arch,
                                      'include_dirs': [str(path) for path in includes],
                                      'defines': args.defines, 'cxx_standard': args.cxx_standard,
                                      **({'entry': args.entry} if args.entry else {})})
        elif args.action == 'batch-ingest':
            require(args.source_root and Path(args.source_root).is_dir(),
                    'batch-ingest requires an existing --source-root directory', 'input_invalid')
            require(args.clang, 'Clang is required for batch-ingest', 'configuration_failure')
            includes = [Path(path).resolve() for path in args.include_dir]
            if args.tilelang_root:
                root = Path(args.tilelang_root).resolve()
                includes.extend((root / 'src', root / '3rdparty/cutlass/include'))
            require(all(path.is_dir() for path in includes), 'CUDA include directory does not exist',
                    'configuration_failure')
            result = compiler_worker({'action': 'batch_ingest', 'extension_root': str(EXTENSIONS),
                                      'source_root': str(Path(args.source_root).resolve()),
                                      'clang': args.clang, 'cuda_path': args.cuda_path, 'arch': args.arch,
                                      'include_dirs': [str(path) for path in includes],
                                      'defines': args.defines, 'cxx_standard': args.cxx_standard,
                                      **({'patterns': args.patterns} if args.patterns else {}),
                                      **({'max_files': args.max_files} if args.max_files else {})})
        elif args.action == 'agents':
            result = catalog()
        else:
            validator = RuntimeValidator.from_args(args)
            if args.action == 'describe':
                print(json.dumps({'ok': True, 'contract': validator.contract}, allow_nan=False))
                return 0
            if args.action == 'validate' and not args.dsl:
                raise LiftError('configuration_failure', 'validate requires --dsl')
            run_root = Path(args.run_root or tempfile.gettempdir()).resolve()
            for repo in CODE_ROOTS:
                if run_root.is_relative_to(repo):
                    raise LiftError('configuration_failure', 'run root must be outside repositories')
            run_root.mkdir(parents=True, exist_ok=True)
            temporary = tempfile.TemporaryDirectory(prefix='intentlift-', dir=run_root)
            work = Path(temporary.name)
            if args.action == 'validate':
                result = validator.validate(args.dsl, work / 'validation')
            else:
                request = {**prepare_request(validator, args.clang, args.cuda_path), 'extension_root': str(EXTENSIONS)}
                result = run_with_retries(request, validator, work, args.model, args.agent_backend,
                                          stop_on_agent_api_failure=args.stop_on_agent_api_failure)
                agent_status = {key: result[key] for key in ('agent_invoked', 'agent_attempts', 'agent_backend')
                                if key in result}
                if result.get('ok'):
                    validated = Path(result['dsl_path'])
                    if args.output:
                        destination = Path(args.output).resolve()
                        if any(destination.is_relative_to(root) for root in (*CODE_ROOTS, work)):
                            raise LiftError('configuration_failure', 'DSL deliverable must be outside code and temporary work directories')
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_text(validated.read_text())
                        result['output'] = str(destination)
                    else:
                        result['dsl'] = validated.read_text()
    except KeyboardInterrupt:
        result = LiftError('interrupted', 'Intentlift execution was interrupted').record()
    except LiftError as exc:
        result = exc.record()
    except Exception as exc:
        result = LiftError('infrastructure_failure', f'{type(exc).__name__}: {exc}').record()
    finally:
        if temporary is not None:
            temporary.cleanup()
    if (args.manifest_output and args.action in {'run', 'ingest', 'batch-ingest'}
            and (args.source or args.source_root) and result.get('ok')):
        manifest = Path(args.manifest_output).resolve()
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        result['manifest_output'] = str(manifest)
    result.update(agent_status)
    result.setdefault('agent_invoked', False)
    if work:
        for field in ('evidence', 'run_directory', 'dsl_path'):
            result.pop(field, None)
        result['temporary_artifacts_removed'] = not work.exists()
    print(json.dumps(result, allow_nan=False), file=sys.stderr if args.agent_backend == 'mcp' else sys.stdout)
    return 0 if result.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main())

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from .agents.config import BACKENDS, catalog
from .agents.context import prepare_request
from .agents.retry import run_with_retries
from .core.errors import LiftError
from .core.sandbox import CODE_ROOTS, EXTENSIONS, compiler_worker
from .validation.runtime import RuntimeValidator, add_input_arguments


def main():
    parser = argparse.ArgumentParser(description='Compile CUDA to IntentDSL; validate every completed run independently')
    parser.add_argument('action', choices=['run', 'describe', 'validate', 'inspect', 'agents'])
    add_input_arguments(parser)
    parser.add_argument('--clang', default=shutil.which('clang++'))
    parser.add_argument('--cuda-path', default='/usr/local/cuda-12.8')
    parser.add_argument('--nvcc', default='/usr/local/cuda/bin/nvcc')
    parser.add_argument('--dsl-backend', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--model', help='Override the selected backend model configuration')
    parser.add_argument('--agent-backend', choices=tuple(BACKENDS), default='api')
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
                result = run_with_retries(request, validator, work, args.model, args.agent_backend)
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
    except LiftError as exc:
        result = exc.record()
    except Exception as exc:
        result = LiftError('infrastructure_failure', f'{type(exc).__name__}: {exc}').record()
    finally:
        if temporary is not None:
            temporary.cleanup()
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

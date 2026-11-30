"""Prepare the same actual CUDA request for the CLI and standalone MCP entry."""
from pathlib import Path
from ..core.errors import LiftError


def prepare_request(validator, clang, cuda_path):
    if not clang:
        raise LiftError('configuration_failure', 'Clang is required for CUDA compilation')
    return {**validator.contract, 'clang': str(Path(clang).resolve()), 'cuda_path': cuda_path,
            'dsl_backend': validator.dsl_backend, 'arch': validator.architecture()}

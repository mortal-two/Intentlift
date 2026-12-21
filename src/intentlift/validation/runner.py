"""Real execution on identical pre-states, compared independently to a CPU reference."""
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from ..core.errors import LiftError
from ..core.sandbox import CODE_ROOTS
from .cases import STORAGE_DTYPES
from .cuda import CudaProgram
from .dsl import DslProgram
from .errors import require
from .numerics import compare, validation_verdict
from .reference import FLOAT_DTYPES
from .verification import validation_cases


GUARD_BYTES = 256
GUARD_PATTERN = 0xA5


def prepare(contract, values, expected, device='cuda'):
    import torch

    arguments, guards = [], []
    for i, parameter in enumerate(contract['parameters']):
        dtype = parameter['dtype']
        if parameter['kind'] == 'scalar':
            arguments.append(values[i])
            guards.append(None)
            continue
        if parameter['mode'] == 'output':
            reference = expected[i].value
            initial = (np.bitwise_not(reference) if dtype not in FLOAT_DTYPES else
                       np.where(np.isnan(reference), 0, np.nan).astype(reference.dtype))
        else:
            initial = values[i]
        value = torch.from_numpy(initial.view(np.int16) if dtype == 'bf16' else initial)
        if dtype == 'bf16':
            value = value.view(torch.bfloat16)
        padding = GUARD_BYTES // value.element_size()
        shape = tuple(parameter['shape'])
        strides = tuple(parameter.get('strides') or _contiguous_strides(shape))
        offset = parameter.get('offset', 0)
        extent = offset + 1 + sum((size - 1) * stride for size, stride in zip(shape, strides))
        storage = torch.empty(extent + 2 * padding, dtype=value.dtype, device=device)
        raw = storage.view(torch.uint8)
        raw.fill_(GUARD_PATTERN)
        argument = torch.as_strided(storage, shape, strides, storage_offset=padding + offset)
        argument.copy_(value)
        arguments.append(argument)
        if argument.is_contiguous() and not offset:
            guards.append((raw, None))
        else:
            protected = torch.ones_like(storage, dtype=torch.bool)
            protected.as_strided(shape, strides, padding + offset).fill_(False)
            guards.append((raw, protected.repeat_interleave(value.element_size())))
    return arguments, guards


def _contiguous_strides(shape):
    strides = []
    stride = 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return tuple(reversed(strides))


def check_guards(guards, condition, *, generated=False):
    kind = 'generated_program_invalid' if generated else 'source_contract_invalid'
    side = 'generated DSL' if generated else 'original CUDA'
    for slot, guard in enumerate(guards):
        if guard is None:
            continue
        raw, protected = guard
        if protected is not None:
            require(bool((raw[protected] == GUARD_PATTERN).all()),
                    f'{side} modified memory outside the logical view', kind, slot=slot,
                    stage='validation.compare', diagnostic_code='buffer_guard_modified', validation_condition=condition)
            continue
        require(bool((raw[:GUARD_BYTES] == GUARD_PATTERN).all()
                     & (raw[-GUARD_BYTES:] == GUARD_PATTERN).all()),
                f'{side} wrote beyond a declared ABI view', kind, stage='validation.compare',
                diagnostic_code='buffer_guard_modified', validation_condition=condition, slot=slot)


def read_buffer(value, dtype):
    cpu = value.detach().cpu()
    if dtype == 'bf16':
        import torch
        return cpu.view(torch.int16).numpy().view(STORAGE_DTYPES['bf16'])
    return cpu.numpy()


def prepare_workspace(work):
    work = Path(work).resolve()
    for repository in CODE_ROOTS:
        require(not work.is_relative_to(repository), 'execution artifacts must be outside repositories')
    work.mkdir(parents=True, exist_ok=False)
    return work


def compare_argument(contract, parameter, actual, values, expected, condition, *, generated=False):
    slot = parameter['position']
    if parameter['kind'] == 'scalar':
        return None
    invalid = 'generated_program_invalid' if generated else 'source_contract_invalid'
    side = 'generated DSL' if generated else 'original CUDA'
    if parameter['mode'] == 'input':
        require(actual.tobytes() == values[slot].tobytes(),
                f'{side} modified a declared input-only view', invalid, slot=slot,
                stage='validation.compare', diagnostic_code='readonly_view_modified', validation_condition=condition)
        return None
    preserve = expected[slot].preserve
    if preserve is not None:
        require(actual[preserve].tobytes() == values[slot][preserve].tobytes(),
                f'{side} modified a protected InOut position', invalid, slot=slot,
                stage='validation.compare', diagnostic_code='protected_inout_modified', validation_condition=condition)
    policy = contract['validation']['reference']['outputs'][str(slot)]
    return {**compare(actual, expected[slot], policy), 'dtype': parameter['dtype'],
            'protected_positions': int(np.count_nonzero(preserve)) if preserve is not None else 0}


def check_original(contract, nvcc, work):
    """Check the original program before starting a potentially long repair session."""
    cuda = CudaProgram(contract, nvcc, prepare_workspace(work))
    try:
        for bound, condition, values, expected in validation_cases(contract):
            cuda.contract = bound
            original, original_guards = prepare(bound, values, expected)
            run_condition(cuda, original, condition, stage='cuda.execute')
            check_guards(original_guards, condition)
            for parameter, buffer in zip(contract['parameters'], original):
                if parameter['kind'] == 'scalar':
                    continue
                outcome = compare_argument(contract, parameter, read_buffer(buffer, parameter['dtype']),
                                           values, expected, condition)
                if outcome is not None and not outcome['passed']:
                    raise LiftError('source_result_mismatch', 'CUDA exceeded the independent reference accuracy contract',
                                    stage='validation.compare', condition=condition,
                                    slot=parameter['position'], cuda=outcome)
    except BaseException:
        # A CUDA execution fault may also be reported while unloading the module.
        with suppress(LiftError):
            cuda.close()
        raise
    cuda.close()
    return {'ok': True}


def run(contract, dsl_source, nvcc, work, dsl_backend='cuda'):
    import torch
    work = prepare_workspace(work)
    os.environ['CUDA_TILE_CACHE_DIR'] = str(work / 'cutile_cache')
    artifact = Path(dsl_source).read_bytes()
    (work / 'generated.intent.py').write_bytes(artifact)
    source_digest = hashlib.sha256(artifact).hexdigest()
    source = artifact.decode()
    dsl = None
    previous = None
    cuda = None
    records = []
    try:
        cuda = CudaProgram(contract, nvcc, work)
        for bound, condition, values, expected in validation_cases(contract):
            cuda.contract = bound
            if previous != bound['parameters']:
                if dsl is not None:
                    dsl.close()
                    dsl = None
                folder = work / f'layout_{len(records)}'
                folder.mkdir()
                try:
                    if dsl_backend == 'cpu':
                        from .cpu import CpuProgram
                        dsl = CpuProgram(source, bound, folder)
                    else:
                        dsl = DslProgram(source, bound, folder, nvcc)
                except LiftError as exc:
                    exc.details.setdefault('stage', 'intentdsl.prepare')
                    exc.details.setdefault('condition', condition)
                    raise
                previous = bound['parameters']
            digest = hashlib.sha256()
            for slot, value in sorted(values.items()):
                digest.update(str(slot).encode())
                digest.update(value.tobytes())
            original, original_guards = prepare(bound, values, expected)
            converted, converted_guards = prepare(bound, values, expected, device=dsl_backend)
            run_condition(cuda, original, condition, stage='cuda.execute')
            check_guards(original_guards, condition)
            run_condition(dsl, converted, condition, stage='intentdsl.execute')
            check_guards(converted_guards, condition, generated=True)
            outputs = []
            for i, p in enumerate(contract['parameters']):
                if p['kind'] == 'scalar':
                    continue
                left = read_buffer(original[i], p['dtype'])
                right = read_buffer(converted[i], p['dtype'])
                cuda_error = compare_argument(contract, p, left, values, expected, condition)
                dsl_error = compare_argument(contract, p, right, values, expected, condition, generated=True)
                if cuda_error is not None:
                    np.savez(work / f'{condition}_output_{i}.npz', cuda=left, dsl=right,
                             reference=expected[i].value)
                    outputs.append({'slot': i, 'passed': cuda_error['passed'] and dsl_error['passed'],
                                    'cuda': cuda_error, 'dsl': dsl_error})
            records.append({'condition': condition, 'input_sha256': digest.hexdigest(),
                            'passed': all(o['passed'] for o in outputs), 'outputs': outputs})
    except BaseException:
        if dsl is not None:
            with suppress(LiftError):
                dsl.close()
        if cuda is not None:
            with suppress(LiftError):
                cuda.close()
        raise
    else:
        dsl.close()
        cuda.close()
    verdict = validation_verdict(records)
    cuda_passed, dsl_passed = verdict['cuda_passed'], verdict['dsl_passed']
    kind = 'pass'
    if not cuda_passed:
        kind = 'source_result_mismatch'
    elif not dsl_passed:
        kind = 'result_mismatch'
    result = {'ok': cuda_passed and dsl_passed, 'kind': kind,
              'source_sha256': contract['source_sha256'], 'dsl_sha256': source_digest,
              'comparison': contract['validation'], 'conditions': records, 'numeric_verdict': verdict,
              'dsl_backend': dsl_backend,
              'device': torch.cuda.get_device_name(), 'cuda_arch': cuda.arch, 'evidence': str(work)}
    if kind != 'pass':
        side = 'CUDA' if kind == 'source_result_mismatch' else 'generated DSL'
        result.update(LiftError(kind, f'{side} exceeded the independent reference accuracy contract',
                                stage='validation.compare', numeric_verdict=verdict).record())
    (work / 'report.json').write_text(json.dumps(result, indent=2))
    return result


def run_condition(program, arguments, condition, *, stage):
    try:
        program.run(arguments)
    except LiftError as exc:
        exc.details.setdefault('stage', stage)
        exc.details.setdefault('condition', condition)
        raise
    except RuntimeError as exc:
        raise LiftError('environment_failure', 'Kernel execution failed', stage=stage,
                        condition=condition, diagnostic=str(exc)[:1200]) from exc

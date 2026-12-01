"""Trusted external CUDA snapshots and fixed validation conditions."""
import hashlib
import json
import math
from pathlib import Path
import re
from ml_dtypes import bfloat16, finfo
import numpy as np
from .errors import require
from .reference import INTEGER_DTYPES, validation_reference


FLOAT_DTYPES = {"f16": np.float16, "bf16": bfloat16, "f32": np.float32}
STORAGE_DTYPES = {**FLOAT_DTYPES, **INTEGER_DTYPES}
I32_MIN, I32_END = -(1 << 31), 1 << 31
LAUNCH_RESOURCES = Path(__file__).with_name("launch_resources.json")


def shared_memory(metadata, digest, source):
    legacy = json.loads(LAUNCH_RESOURCES.read_text()).get(digest)
    supplied = metadata.get("dynamic_shared_bytes")
    if supplied is not None:
        size, basis = supplied, "snapshot metadata"
        require(legacy is None or size == legacy["dynamic_shared_bytes"],
                "declared dynamic shared memory differs from the verified snapshot resource")
    elif legacy is not None:
        size, basis = legacy["dynamic_shared_bytes"], legacy["basis"]
    else:
        require(b'extern __shared__' not in source,
                'snapshot lacks trusted dynamic shared-memory size', 'bench_unsupported')
        size, basis = 0, "no dynamic shared allocation"
    require(type(size) is int and 0 <= size <= 48 * 1024,
            'unsupported dynamic shared-memory launch size', 'bench_unsupported')
    return size, basis


def interface_types(parameters):
    return sorted((p["dtype"], p["mode"]) for p in parameters)


CAST_ABI = [("f32", "input"), ("i32", "output")]
INDEXED_ABI = [("f32", "input"), ("f32", "output"), ("i32", "output")]
INTEGER_ADD_ABI = {((tag, 'input'), (tag, 'input'), (tag, 'output')): tag for tag in ('i32', 'i64')}
BYTE_MOVE_ABI = {((tag, 'input'), (tag, 'output')): tag for tag in ('i8', 'u8')}
BYTE_PRODUCT_ABI = {tuple(sorted(((tag, 'input'), (tag, 'input'), ('i32', 'output')))): tag
                    for tag in ('i8', 'u8')}


def describe(dataset, case, tilelang_root):
    root = Path(dataset).resolve()
    source = (root / "cuda/generated" / (case + ".cu")).resolve()
    require(source.parent == root / "cuda/generated", "case must be a direct Dataset entry")
    require(source.is_file() and source.with_suffix('.json').is_file(), "Dataset CUDA source/metadata missing", "environment_failure")
    metadata = json.loads(source.with_suffix('.json').read_text())
    cuda_bytes = source.read_bytes()
    digest = hashlib.sha256(cuda_bytes).hexdigest()
    require(digest == metadata["cuda_sha256"], "Dataset source digest differs from its fixed metadata")
    abi = metadata["cuda_abi"]["parameters"]
    require(all(p["dtype"] in STORAGE_DTYPES
                and p["kind"] == "pointer" and 1 <= len(p["shape"]) <= 4
                and all(type(dim) is int and dim > 0 for dim in p["shape"])
                and p["mode"] in {"input", "output", "inout"} for p in abi),
            "Bench requires static views of rank at most four and a supported dtype", "bench_unsupported")
    require([p["position"] for p in abi] == list(range(len(abi))), "parameter positions must be contiguous")
    require(any(p["mode"] != "input" for p in abi), "no observable outputs")
    dtypes = [p["dtype"] for p in abi]
    types = interface_types(abi)
    integer_conversion = types == CAST_ABI
    indexed_selection = types == INDEXED_ABI
    integer_arithmetic = INTEGER_ADD_ABI.get(tuple(types))
    byte_move = BYTE_MOVE_ABI.get(tuple(types))
    byte_product = BYTE_PRODUCT_ABI.get(tuple(types))
    if any(dtype in INTEGER_DTYPES for dtype in dtypes):
        require(integer_conversion or indexed_selection or integer_arithmetic or byte_move or byte_product,
                'unsupported integer ABI', 'bench_unsupported')
    if integer_conversion:
        require(math.prod(abi[0]["shape"]) == math.prod(abi[1]["shape"]),
                "integer conversion input and output must have the same extent", "bench_unsupported")
    if indexed_selection:
        require(all(len(p['shape']) == 2 for p in abi)
                and len({p['shape'][0] for p in abi}) == 1
                and len({p['shape'][1] for p in abi if p['mode'] == 'output'}) == 1,
                "indexed selection requires equal row counts and matching value/index outputs", "bench_unsupported")
    launch = metadata["launch"]
    require(all(str(v).isdigit() and int(v) > 0 for v in launch.values()),
            "Bench requires concrete positive launch dimensions", "bench_unsupported")
    grid = [int(launch.get('blockIdx.' + axis, 1)) for axis in 'xyz']
    block = [int(launch.get('threadIdx.' + axis, 1)) for axis in 'xyz']
    shared, shared_basis = shared_memory(metadata, digest, cuda_bytes)
    tl = Path(tilelang_root).resolve()
    includes = [tl / 'src', tl / '3rdparty/cutlass/include']
    require(all(p.is_dir() for p in includes), "TileLang snapshot header roots missing", "environment_failure")
    force_includes = []
    if b'tl::store_global_256' in cuda_bytes or b'tl::store_global_256_conditional' in cuda_bytes:
        header = includes[0] / 'tl_templates/cuda/copy_sm100.h'
        require(header.is_file(), "TileLang 256-bit store helper is missing", "environment_failure")
        force_includes.append(str(header))
    dtype = dtypes[0] if len(set(dtypes)) == 1 else "mixed"
    basis = "fixed ABI extents; finite normal/uniform values, zeros/signs, IEEE boundaries; reproducible seeds"
    for tag in ("f16", "bf16"):
        if tag in dtypes:
            basis += f"; finite {tag} subnormals and adjacent normals"
    if indexed_selection:
        basis += "; repeated values and selection threshold ties"
    validation = {"dtype": dtype, "parameter_dtypes": dtypes, "comparison": "independent_reference",
                  "reference": validation_reference(digest, abi),
                  "equal_nan": True, "signed_zero": "numeric_equal",
                  "conditions": list(condition_names(abi)), "basis": basis}
    if validation['reference']['operation'] == 'rms_norm':
        validation["basis"] += "; finite RMS extremes within the FP32 square-sum range"
    if integer_arithmetic:
        require(validation['reference']['operation'] == 'add',
                'signed integer input domain is registered for addition', 'bench_unsupported')
        bits = np.iinfo(INTEGER_DTYPES[integer_arithmetic]).bits - 2
        validation.update(basis=f'{integer_arithmetic} operands in [-2**{bits}, 2**{bits}), including endpoints',
                          equal_nan=False)
        validation.pop("signed_zero")
    if byte_move:
        require(validation['reference']['operation'] == 'transpose',
                'full byte range is registered for transpose', 'bench_unsupported')
        validation.update(basis=f'{byte_move} full range, all byte patterns and reproducible seeds',
                          equal_nan=False)
        validation.pop('signed_zero')
    if byte_product:
        require(validation['reference']['operation'] == 'mul',
                'widened byte product requires a multiplication reference', 'bench_unsupported')
        validation.update(basis=f'{byte_product} input bits, exact i32 multiplication, reproducible seeds',
                          equal_nan=False)
        validation.pop('signed_zero')
    if b'tl::CumSum2D<' in cuda_bytes and dtype == 'f32':
        validation["conditions"].append("scan_rounding")
        validation["basis"] += "; cancellation and large/small values across warp segments"
    if (types == [('f32', 'input'), ('f32', 'output')]
            and re.search(rb'\b(?:sinf|cosf)\s*\(', cuda_bytes)):
        validation["conditions"].append("trig_range_reduction")
        validation["basis"] += "; neighbors of quadrant boundaries and large finite signed angles"
    if (types == [('f16', 'input'), ('f16', 'output')]
            and len(abi[0]['shape']) == 2 and abi[0]['shape'] == abi[1]['shape']
            and all(op in cuda_bytes for op in (b'tl::AllReduce<tl::MaxOp', b'tl::AllReduce<tl::SumOp',
                                                 b'exp2f(', b'log2f('))):
        validation["conditions"].extend(("normalization_reduction_edges", "normalization_scales_seed_53"))
        validation["conditions"].extend(f"normalization_rounding_seed_{seed}" for seed in range(32))
        validation["basis"] += "; ties, near ties, finite tails, and 32 seeded draws for half-precision rounding"
    if integer_conversion:
        validation.update({
            "basis": "finite representable f32-to-i32 values; seeded, signed, truncation and integer-range cases",
            "input_domain": {"finite": True, "minimum": I32_MIN, "maximum_exclusive": I32_END},
            "equal_nan": False,
        })
        validation.pop("signed_zero")
    return {"source": str(source), "source_sha256": digest, "entry": metadata['entry_name'],
            "parameters": abi, "grid": grid, "block": block, "shared_mem": shared,
            "shared_mem_basis": shared_basis,
            "include_dirs": [str(p) for p in includes], "force_includes": force_includes,
            "validation": validation}


def condition_names(parameters):
    base = ('normal_seed_17', 'normal_seed_83', 'uniform_seed_23', 'zeros_and_signs')
    dtypes = {p['dtype'] for p in parameters}
    types = interface_types(parameters)
    if types == CAST_ABI:
        return base + ('i32_truncation_boundaries', 'i32_range_boundaries')
    if tuple(types) in INTEGER_ADD_ABI:
        return base + (f'{INTEGER_ADD_ABI[tuple(types)]}_add_boundaries',)
    if tuple(types) in BYTE_MOVE_ABI:
        return ('integer_seed_17', 'integer_seed_83', 'integer_seed_23', 'byte_patterns')
    if tuple(types) in BYTE_PRODUCT_ABI:
        return ('integer_seed_17', 'integer_seed_83', 'integer_seed_23', 'byte_patterns', 'byte_patterns_high')
    base += ('ieee_boundaries',)
    if types == INDEXED_ABI:
        return base + ('selection_ties',)
    return base + tuple(f'{tag}_subnormals' for tag in ('f16', 'bf16') if tag in dtypes)


def int_conversion_edges():
    dtype = np.float32
    one = dtype(1)
    near_one = np.array([np.nextafter(one, dtype(0)), one, np.nextafter(one, dtype(2)),
                         0.5, 1.75, 2.25, np.nextafter(dtype(0), one)], dtype=dtype)
    upper = np.nextafter(dtype(I32_END), dtype(0))
    lower = dtype(I32_MIN)
    return {
        'i32_truncation_boundaries': np.concatenate(([dtype(0), dtype(-0.0)], near_one, -near_one)),
        'i32_range_boundaries': np.array([lower, np.nextafter(lower, dtype(0)),
                                          upper, np.nextafter(upper, dtype(0)),
                                          16777215, -16777215, 16777216, -16777216,
                                          16777218, -16777218], dtype=dtype),
    }


def trig_angles():
    quadrants = (np.array([0, 1, 2, 3, 4, 63, 1024, 65537, 2**20], dtype=np.float64)
                 * (math.pi / 2)).astype(np.float32)
    neighbors = np.stack((np.nextafter(quadrants, -np.float32(np.inf)), quadrants,
                          np.nextafter(quadrants, np.float32(np.inf))), axis=1).reshape(-1)
    magnitudes = np.array([2**24, 2**48, 2**80, 2**120, np.finfo(np.float32).max], dtype=np.float32)
    values = np.concatenate((neighbors, magnitudes))
    return np.concatenate((values, -values))


def normalization_values(condition, shape, rng):
    rows, width = shape
    if condition == 'normalization_reduction_edges':
        patterns = (
            [0.0],
            [1.0, float(np.nextafter(np.float16(1), np.float16(0)))],
            [0.0, -16.0, -2.0, -8.0, -65504.0],
            [65504.0, 65472.0, -65504.0, -32768.0],
        )
        return np.stack([np.resize(np.asarray(patterns[row % len(patterns)], dtype=np.float16), width)
                         for row in range(rows)])
    if condition == 'normalization_scales_seed_53':
        scales = np.resize([0.125, 1.0, 4.0, 16.0], rows)
        offsets = np.resize([0.0, -32.0, 16.0, 64.0], rows)
    else:
        scales = np.resize([0.125, 0.5, 1.0, 2.0], rows)
        offsets = np.zeros(rows)
    return (rng.standard_normal(shape) * scales[:, None] + offsets[:, None]).astype(np.float16)


def integer_values(condition, size, slot, rng, dtype):
    info = np.iinfo(dtype)
    if info.bits == 8:
        if condition in {'byte_patterns', 'byte_patterns_high'}:
            offset = 128 if condition == 'byte_patterns_high' else 0
            values = info.min + (np.arange(size) + offset + slot * 31) % 256
            return values.astype(dtype)
        return rng.integers(info.min, info.max + 1, size=size, dtype=dtype)
    limit = 1 << (info.bits - 2)
    if condition.endswith('_add_boundaries'):
        first_inexact_float = (1 << (24 if info.bits == 32 else 53)) + 1
        values = [-limit, limit - 1, first_inexact_float, -first_inexact_float, 0, 1, -1]
        return np.resize(np.asarray(values, dtype=dtype), size)
    if condition == 'zeros_and_signs':
        return np.roll(np.resize(np.asarray([0, 1, -1, 2, -2], dtype=dtype), size), slot)
    return rng.integers(-limit, limit, size=size, dtype=dtype)


def inputs(contract):
    ieee = {}
    for tag, dtype in FLOAT_DTYPES.items():
        limits = finfo(dtype)
        ieee[tag] = np.asarray([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan,
                                limits.tiny, np.nextafter(dtype(0), dtype(1)), limits.max], dtype=dtype)
    domain = contract['validation'].get('input_domain')
    int_edges = int_conversion_edges() if domain is not None else {}
    for condition in contract['validation']['conditions']:
        seed = int(condition.rsplit('_', 1)[-1]) if '_seed_' in condition else 0
        rng = np.random.default_rng(seed)
        values = {}
        for i, p in enumerate(contract['parameters']):
            if p['mode'] == 'output':
                continue
            n = math.prod(p['shape'])
            tag = p['dtype']
            dtype = STORAGE_DTYPES[tag]
            if tag in INTEGER_DTYPES:
                value = integer_values(condition, n, i, rng, dtype)
            elif condition.startswith('normalization_'):
                value = normalization_values(condition, p['shape'], rng)
            elif condition.startswith('normal'):
                value = rng.standard_normal(n).astype(dtype)
            elif condition.startswith('uniform'):
                value = rng.uniform(-8, 8, n).astype(dtype)
            elif condition == 'zeros_and_signs':
                value = np.resize(np.array([0., -0., 1., -1., 2., -2.], dtype=dtype), n)
                value = np.roll(value, i)
            elif condition in int_edges:
                value = np.roll(np.resize(int_edges[condition], n), i)
            elif condition == 'selection_ties':
                width = p['shape'][1]
                offsets = np.resize(np.asarray([0, -1, 0, -2, -3, -2], dtype=dtype), width)
                signs = np.resize(np.asarray([-32768, -8192, 0, 32768], dtype=dtype), p['shape'][0])
                value = (signs[:, None] + offsets).reshape(-1)
            elif condition == 'scan_rounding':
                cancellation = np.asarray([2**24, 1, -(2**24), 3, 1, -3, -1, 0.5, -0.25], dtype=dtype)
                value = np.roll(np.resize(cancellation, n), i)
            elif condition == 'trig_range_reduction':
                value = np.resize(trig_angles(), n)
            elif condition in {'f16_subnormals', 'bf16_subnormals'}:
                if condition == f'{tag}_subnormals':
                    limits = finfo(dtype)
                    step = float(limits.smallest_subnormal)
                    units = int(float(limits.tiny) / step)
                    multiples = (np.arange(n) * 31 + i * 769) % (2 * units + 1) - units
                    value = (multiples * step).astype(dtype)
                else:
                    value = np.ones(n, dtype=dtype)
            else:
                edges = ieee[p['dtype']]
                if contract['validation']['reference']['operation'] == 'rms_norm':
                    # Stay within the source's FP32 sum-of-squares range.
                    edges = edges.copy()
                    edges[-1] = math.sqrt(float(np.finfo(dtype).max) / (2 * p['shape'][-1]))
                value = np.roll(np.resize(edges, n), i)
            if domain is not None:
                require(np.isfinite(value).all() and (value >= I32_MIN).all() and (value < I32_END).all(),
                        'Bench generated values outside the defined f32-to-i32 domain')
            values[i] = value.reshape(p['shape']).copy()
        yield condition, values

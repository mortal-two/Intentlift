"""Select and normalize the CUDA definition before running extensions."""
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from .cuda_declarations import may_reference_source_definition, select_program, source_declarations
from .errors import LiftError, require
from .frontend_compat import RULES_FILE, declarations_header, matching_overloads, missing_overloads
from .frontend_rules import load_ast_rules


def source_bytes(location, source, path):
    begin, end = location.get("begin", {}), location.get("end", {})
    if any("expansionLoc" in endpoint or "includedFrom" in endpoint
           or ("file" in endpoint and Path(endpoint["file"]).resolve() != path)
           for endpoint in (begin, end)):
        return None
    if "offset" not in begin or "offset" not in end or "tokLen" not in end:
        return None
    lo, hi = begin["offset"], end["offset"] + end["tokLen"]
    return source[lo:hi] if 0 <= lo < hi <= len(source) else None


def normalize(node, source, path, entry, function_kinds, source_text_kinds, locations, line_starts):
    """Keep semantic AST data and the explicit token spelling of resolved callees."""
    if isinstance(node, list):
        for item in node:
            normalize(item, source, path, entry, function_kinds, source_text_kinds, locations, line_starts)
        return
    if not isinstance(node, dict):
        return

    location = node.pop("range", {})
    loc = node.pop("loc", None) or location.get("begin", {})
    if node.get("id") and (node.get("kind", "").endswith("Decl")
                           or "referencedDecl" in node or "referencedMemberDecl" in node):
        macro = "expansionLoc" in loc
        loc = loc.get("expansionLoc", loc)
        offset = loc.get("offset")
        if (type(offset) is int and 0 <= offset < len(source) and "includedFrom" not in loc
                and ("file" not in loc or Path(loc["file"]).resolve() == path)):
            line = bisect_right(line_starts, offset)
            locations[node["id"]] = {"line": line, "column": offset - line_starts[line - 1] + 1}
            if macro:
                locations[node["id"]]["macro_expanded"] = True
    node.pop("mangledName", None)
    if node.get("kind") in source_text_kinds:
        spelling = source_bytes(location, source, path)
        if spelling is not None:
            node["source_text"] = spelling.decode("latin-1")
    if node.get("kind") == "FunctionDecl" and node.get("name") == entry:
        del node["name"]
    reference = node.get("referencedDecl", {})
    if (node.get("kind") == "DeclRefExpr"
            and reference.get("kind") in function_kinds
            and not (reference.get("kind") == "FunctionDecl" and reference.get("name") == entry)):
        begin, end = location.get("begin", {}), location.get("end", {})
        if any("expansionLoc" in endpoint for endpoint in (begin, end)):
            node["macro_expanded"] = True
        else:
            spelling = source_bytes(location, source, path)
            if spelling is not None:
                node["spelling"] = b"".join(spelling.split()).decode("latin-1")
    for value in node.values():
        normalize(value, source, path, entry, function_kinds, source_text_kinds, locations, line_starts)


def cubin_command(nvcc, arch, contract, image):
    command = [nvcc, "--cubin", "-x", "cu", "-std=" + contract.get("cxx_standard", "c++17"),
               "-O2", "-arch=" + arch, "--fmad=false", "--ftz=false"]
    for directory in contract["include_dirs"]:
        command += ["-I", directory]
    command.extend("-D" + define for define in contract.get("defines", []))
    for header in contract.get("force_includes", []):
        command += ["-include", header]
    return [*command, contract["source"], "-o", str(image)]


def retry_intrinsic_overloads(request, path, command, failed, overloads):
    failures = missing_overloads(failed.stderr, path, request["cuda_path"])
    if not failures or "nvcc" not in request:
        return failed, ()
    with TemporaryDirectory(prefix="cuda-compat-") as directory:
        image = Path(directory) / "original.cubin"
        try:
            original = subprocess.run(cubin_command(request["nvcc"], request["arch"], request, image),
                                      capture_output=True, text=True)
        except OSError as exc:
            raise LiftError("environment_failure", "nvcc unavailable for CUDA overload diagnosis",
                            tool="nvcc") from exc
        if original.returncode < 0 or "nvcc fatal" in original.stderr:
            raise LiftError("environment_failure", "nvcc failed during CUDA overload diagnosis",
                            tool="nvcc", diagnostic=original.stderr[-2000:])
        require(original.returncode == 0 and image.is_file(),
                "Original CUDA did not compile with nvcc after Clang overload failure",
                "source_compile_failed", diagnostic=failed.stderr[-2000:], nvcc_diagnostic=original.stderr[-2000:])

        active = matching_overloads(overloads, failures)
        details = {"diagnostic_code": "cuda_intrinsic_overload", "rules_file": RULES_FILE,
                   "intrinsics": failures, "original_nvcc_compiled": True,
                   "diagnostic": failed.stderr[-3000:], "active_overloads": active}
        if not active:
            raise LiftError("capability_missing", "Clang lacks a compatible CUDA intrinsic overload", **details)
        header = Path(directory) / "intrinsic_declarations.h"
        header.write_text(declarations_header(active))
        compatible = subprocess.run([*command[:-1], "-include", str(header), command[-1]],
                                    capture_output=True, text=True)
        if compatible.returncode < 0:
            raise LiftError("environment_failure", "Clang terminated during CUDA overload retry",
                            diagnostic=compatible.stderr[-2000:])
        if compatible.returncode:
            kind = ("capability_missing" if missing_overloads(compatible.stderr, path, request["cuda_path"])
                    else "extension_invalid")
            raise LiftError(kind, "Clang still failed with candidate CUDA intrinsic declarations",
                            **details, compatibility_diagnostic=compatible.stderr[-2500:])
        return compatible, active


def classify_clang_source_failure(request, path, failed):
    """Turn a Clang-only source failure into an Agent-repairable diagnostic.

    The CUDA compiler is the independent authority for whether the source is
    a valid CUDA translation unit.  We only expose a capability gap when nvcc
    accepts the same bytes and launch target.  Toolchain failures remain hard
    environment failures and source failures seen by both compilers remain
    ordinary source errors.
    """
    if not request.get("nvcc"):
        return
    with TemporaryDirectory(prefix="cuda-clang-diagnosis-") as directory:
        image = Path(directory) / "original.cubin"
        try:
            original = subprocess.run(cubin_command(request["nvcc"], request["arch"], request, image),
                                      capture_output=True, text=True)
        except OSError as exc:
            raise LiftError("environment_failure", "nvcc unavailable for CUDA frontend diagnosis",
                            tool="nvcc") from exc
        if original.returncode < 0 or "nvcc fatal" in original.stderr:
            raise LiftError("environment_failure", "nvcc failed during CUDA frontend diagnosis",
                            tool="nvcc", diagnostic=original.stderr[-2000:])
        if original.returncode == 0 and image.is_file():
            raise LiftError("capability_missing", "Clang rejected CUDA that nvcc compiled",
                            diagnostic_code="cuda_frontend_compatibility", source=str(path),
                            clang_diagnostic=failed.stderr[-3000:], nvcc_compiled=True)


def parse_source_program(command, path, source, entry_symbol, active_overloads, ast_rules):
    with TemporaryDirectory(prefix="cuda-declarations-") as directory, TemporaryFile() as errors:
        options = command[:-3]
        if active_overloads:
            header = Path(directory) / "intrinsic_declarations.h"
            header.write_text(declarations_header(active_overloads))
            options = [*options, "-include", str(header)]
        with subprocess.Popen([*options, str(path)], stdout=subprocess.PIPE, stderr=errors) as clang:
            declarations = source_declarations(iter(clang.stdout), path, source, ast_rules)
            program = select_program(declarations, entry_symbol, ast_rules)
            status = clang.wait()
        errors.seek(0)
        if status:
            raise LiftError("environment_failure", "Clang could not collect source-local CUDA definitions",
                            diagnostic=errors.read().decode(errors="replace")[-2000:])
        return program


def cuda_options(request):
    # Keep CUDA SDK detection enabled. Clang uses its version even in syntax
    # checks to interpret launch syntax in source files that include host code.
    command = [request["clang"], "-x", "cuda", "--cuda-path=" + request["cuda_path"],
               "--cuda-gpu-arch=" + request["arch"], "--cuda-device-only",
               "-Wno-unknown-cuda-version", "-Wno-deprecated-literal-operator",
               "-std=" + request.get("cxx_standard", "c++17")]
    arch = re.fullmatch(r"sm_(\d+)[af]?", request["arch"])
    if arch:
        # nvcc defines this for its selected device targets. CUDA headers may
        # incorporate it into exported C++ names.
        command.append(f"-D__CUDA_ARCH_LIST__={int(arch[1]) * 10}")
    for directory in request["include_dirs"]:
        command += ["-I", directory]
    command.extend("-D" + define for define in request.get("defines", []))
    for header in request.get("force_includes", []):
        command += ["-include", header]
    return command


def cuda_dependencies(request):
    """Get the preprocessor's active dependencies for the selected input."""
    path = Path(request["source"]).resolve()
    require(hashlib.sha256(path.read_bytes()).hexdigest() == request["source_sha256"],
            "source changed since the input contract was loaded", "input_invalid")
    result = subprocess.run([*cuda_options(request), "-M", "-MT", "intentlift", str(path)],
                            capture_output=True, text=True)
    require(result.returncode == 0 and result.stdout.startswith("intentlift:"),
            "Clang could not collect dependencies for the current CUDA input", "extension_invalid",
            diagnostic_code="cuda_dependency_discovery_failed", diagnostic=result.stderr[-2000:])
    dependencies = result.stdout.removeprefix("intentlift:").replace("\\\n", " ")
    names = re.findall(r"(?:\\.|[^\\\s])+", dependencies)
    return [re.sub(r"\\(.)", r"\1", name).replace("$$", "$") for name in names]


def cuda_entries(roots, name=None, containers=None):
    """Find compiled CUDA definitions by their linkage identity."""
    entries = {}
    for root in roots:
        pending = [root]
        while pending:
            node = pending.pop()
            kind = node.get("kind")
            children = node.get("inner", [])
            if containers is None or kind in containers:
                pending.extend(children)
            symbol = node.get("mangledName")
            if (kind == "FunctionDecl" and symbol and (name is None or node.get("name") == name)
                    and {"CUDAGlobalAttr", "CompoundStmt"} <= {child.get("kind") for child in children}):
                entries[symbol] = node
    return entries


def describe_entry(symbol, node):
    children = node.get("inner", [])
    return {"name": node["name"], "symbol": symbol, "type": node.get("type", {}).get("qualType"),
            "parameters": [{"name": child.get("name"), "type": child.get("type", {}).get("qualType")}
                           for child in children if child["kind"] == "ParmVarDecl"],
            "template_arguments": [{key: child[key] for key in ("value", "type") if key in child}
                                   for child in children if child["kind"] == "TemplateArgument"]}


def lexical_kernel_candidates(source):
    """Collect conservative CUDA entry candidates when Clang cannot finish.

    This is an intake fallback.  It never claims that the source is compilable
    or that a declaration is semantically complete.  The original bytes and
    the diagnostic remain authoritative for the later compiler path.
    """
    text = source.decode("latin-1")
    candidates = []
    marker = re.compile(r"\b__global__\b")
    for match in marker.finditer(text):
        start = max(text.rfind(";", 0, match.start()), text.rfind("{", 0, match.start())) + 1
        open_paren = text.find("(", match.end())
        if open_paren < 0 or open_paren - match.end() > 4096:
            continue
        prefix = text[start:open_paren]
        name_match = re.search(r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*$", prefix)
        if not name_match:
            continue
        depth, close_paren = 0, None
        for index in range(open_paren, len(text)):
            char = text[index]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close_paren = index
                    break
        if close_paren is None:
            continue
        line = text.count("\n", 0, match.start()) + 1
        name = name_match.group(1)
        if name in {"__launch_bounds__", "__attribute__"}:
            continue
        candidate = {
            "name": name.rsplit("::", 1)[-1],
            "qualified_name": name,
            "symbol": None,
            "type": text[start:close_paren + 1].strip(),
            "parameters_text": text[open_paren + 1:close_paren].strip(),
            "template_arguments": [],
            "source": {"line": line, "offset": match.start()},
            "complete": False,
        }
        identity = (candidate["qualified_name"], candidate["source"]["offset"])
        if identity not in {(item["qualified_name"], item["source"]["offset"]) for item in candidates}:
            candidates.append(candidate)
    return candidates


def filtered_ast(output):
    decoder = json.JSONDecoder()
    position = 0
    non_whitespace = re.compile(r"\S")
    while match := non_whitespace.search(output, position):
        node, position = decoder.raw_decode(output, match.start())
        yield node


def discover(request, rules):
    path = Path(request["source"])
    source = path.read_bytes()
    with TemporaryFile() as errors, subprocess.Popen(
            [*cuda_options(request), "-fsyntax-only", "-Xclang", "-ast-dump=json", str(path)],
            stdout=subprocess.PIPE, stderr=errors) as clang:
        declaration_rules = {**rules, "function_kinds": [*rules["function_kinds"], "FunctionTemplateDecl"]}
        roots = source_declarations(iter(clang.stdout), path, source, declaration_rules)
        entries = cuda_entries(roots, request.get("entry"))
        status = clang.wait()
        errors.seek(0)
        require(status == 0, "Clang could not inspect CUDA source",
                "environment_failure" if status < 0 else "source_compile_failed",
                diagnostic=errors.read().decode(errors="replace")[-3000:])
    require(path.read_bytes() == source, "source changed while Clang parsed it", "input_invalid")
    kernels = [describe_entry(symbol, node) for symbol, node in sorted(entries.items())]
    known_names = {item["name"] for item in kernels}
    unresolved = [item for item in lexical_kernel_candidates(source)
                  if item["name"] not in known_names]
    return {"source_sha256": hashlib.sha256(source).hexdigest(), "arch": request["arch"],
            "kernels": kernels, "unresolved_kernels": unresolved,
            "analysis_complete": not unresolved}


def ingest(request, rules):
    """Accept a CUDA translation unit before a validation contract exists.

    Intake is deliberately broader than the verified ``run`` contract.  It
    records every discoverable CUDA entry and preserves a Clang diagnostic when
    only the lexical fallback was possible.  No generated DSL is accepted by
    this operation and no validation result is implied.
    """
    path = Path(request["source"]).resolve()
    require(path.is_file(), "CUDA source file is missing", "input_invalid")
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    try:
        result = discover(request, rules)
    except LiftError as exc:
        if exc.kind not in {"source_compile_failed", "capability_missing"}:
            raise
        diagnostic = exc.record()
        text = json.dumps(diagnostic, ensure_ascii=False)
        toolchain_markers = ("cannot find CUDA installation", "cannot find libdevice",
                             "cannot find cuda device library", "unable to execute command")
        if any(marker in text for marker in toolchain_markers):
            raise LiftError("environment_failure", "CUDA toolchain is unavailable for intake",
                            diagnostic_code="cuda_toolchain_unavailable", cause=diagnostic) from exc
        result = {"source_sha256": digest, "arch": request["arch"],
                  "kernels": lexical_kernel_candidates(source),
                  "analysis_complete": False,
                  "diagnostic": diagnostic}
        return {"accepted": True, "intake": "cuda", **result}
    return {"accepted": True, "intake": "cuda", "analysis_complete": True, **result}


def batch_ingest(request, rules):
    """Build a source index for a directory without requiring per-kernel JSON."""
    root = Path(request["source_root"]).resolve()
    require(root.is_dir(), "CUDA source root is missing", "input_invalid")
    patterns = request.get("patterns") or ["*.cu", "*.cuh", "*.cpp", "*.cc", "*.cxx",
                                           "*.h", "*.hpp", "*.inc", "*.inl"]
    paths = sorted({path for pattern in patterns for path in root.rglob(pattern)
                    if path.is_file() and not path.is_symlink()})
    limit = request.get("max_files")
    if limit is not None:
        require(type(limit) is int and limit > 0, "max_files must be a positive integer", "input_invalid")
        paths = paths[:limit]
    entries, failures = [], []
    for path in paths:
        try:
            item = ingest({**request, "source": str(path)}, rules)
            entries.append({"source": str(path), **item})
        except LiftError as exc:
            if exc.kind == "environment_failure":
                raise
            failures.append({"source": str(path), "diagnostic": exc.record()})
    return {"accepted": True, "source_root": str(root), "files_seen": len(paths),
            "files": entries, "failures": failures}


def parse(request, overloads=(), ast_rules=None):
    if ast_rules is None:
        ast_rules = load_ast_rules(Path(__file__).resolve().parents[1] / "extensions")
    path = Path(request["source"]).resolve()
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == request["source_sha256"],
            "source changed since Bench described it", "input_invalid")
    command = cuda_options(request)
    command += ["-fsyntax-only", "-Xclang", "-ast-dump=json", "-Xclang",
                "-ast-dump-filter=" + request["entry"], str(path)]
    active_overloads = ()
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        errors = [line for line in result.stderr.splitlines() if "error:" in line]
        warnings = [name for name in ast_rules["retry_warnings"] if any(line.endswith(f"[-W{name}]") for line in errors)]
        if warnings and all(any(line.endswith(f"[-W{name}]") for name in warnings) for line in errors):
            # Retry only warning diagnostics identified by Clang. The original
            # source and the resulting AST still go through independent checks.
            command = [*command[:-3], *(f"-Wno-{name}" for name in warnings), *command[-3:]]
            result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode < 0:
        raise LiftError("environment_failure", "Clang terminated during CUDA parsing",
                        diagnostic=result.stderr[-2000:])
    if result.returncode:
        result, active_overloads = retry_intrinsic_overloads(request, path, command, result, overloads)
    if result.returncode:
        classify_clang_source_failure(request, path, result)
    require(result.returncode == 0, "Clang could not parse CUDA", "source_compile_failed",
            diagnostic=result.stderr[-3000:])
    roots = list(filtered_ast(result.stdout))
    available = cuda_entries(roots, request["entry"])
    requested = request.get("entry_symbol")
    details = {"entry": request["entry"], "candidates": [describe_entry(symbol, node)
               for symbol, node in sorted(available.items())]}
    require(available, "CUDA entry has no instantiated kernel definition", "input_invalid",
            diagnostic_code="cuda_entry_missing", **details)
    require(requested in available if requested else len(available) == 1,
            "Select a unique CUDA entry with entry_symbol", "input_invalid",
            diagnostic_code="cuda_entry_selection", requested_symbol=requested, **details)
    symbol = requested or next(iter(available))
    definitions = cuda_entries(roots, request["entry"], ast_rules["entry_containers"])
    require(symbol in definitions, "CUDA frontend rules cannot bind the selected kernel definition",
            "capability_missing", diagnostic_code="cuda_entry_binding", rules_file="frontend_ast.json",
            selected_symbol=symbol, **details)
    function = definitions[symbol]
    helpers, records, constants = {}, [], {}
    if may_reference_source_definition(function, source, request["entry"], ast_rules):
        program = parse_source_program(command, path, source, symbol, active_overloads, ast_rules)
        if program is not None:
            function, helpers, records, constants = program
    require(hashlib.sha256(path.read_bytes()).hexdigest() == request["source_sha256"],
            "source changed while Clang parsed it", "input_invalid")
    function_kinds = set(ast_rules["function_kinds"])
    source_text_kinds = set(ast_rules["source_text_kinds"])
    locations = {}
    line_starts = [0, *(match.end() for match in re.finditer(rb"\n", source))]
    for node in (function, helpers, records, constants):
        normalize(node, source, path, request["entry"], function_kinds, source_text_kinds, locations, line_starts)
    contract = {key: request[key] for key in ("grid", "block", "shared_mem")}
    contract["parameters"] = [
        {key: parameter[key] for key in ("position", "name", "dtype", "shape", "mode", "kind", "input_range", "strides", "offset")
         if key in parameter}
        for parameter in request["parameters"]
    ]
    return {"function": function, "device_functions": helpers, "records": records,
            "constants": constants, "contract": contract}, locations

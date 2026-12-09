"""Select and normalize the CUDA definition before running extensions."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from .cuda_declarations import may_reference_source_definition, select_program, source_declarations
from .errors import LiftError, require
from .frontend_compat import RULES_FILE, declarations_header, matching_overloads, missing_overloads


def normalize(node, source, path, entry):
    """Keep semantic AST data and the explicit token spelling of resolved callees."""
    if isinstance(node, list):
        for item in node:
            normalize(item, source, path, entry)
        return
    if not isinstance(node, dict):
        return

    location = node.pop("range", {})
    node.pop("loc", None)
    node.pop("mangledName", None)
    if node.get("kind") == "FunctionDecl" and node.get("name") == entry:
        del node["name"]
    reference = node.get("referencedDecl", {})
    if (node.get("kind") == "DeclRefExpr"
            and reference.get("kind") in {"FunctionDecl", "CXXMethodDecl"}
            and not (reference.get("kind") == "FunctionDecl" and reference.get("name") == entry)):
        begin, end = location.get("begin", {}), location.get("end", {})
        if any("expansionLoc" in endpoint for endpoint in (begin, end)):
            node["macro_expanded"] = True
        elif ("offset" in begin and "offset" in end and "tokLen" in end
              and all("includedFrom" not in p and ("file" not in p or Path(p["file"]).resolve() == path)
                      for p in (begin, end))):
            lo, hi = begin["offset"], end["offset"] + end["tokLen"]
            if 0 <= lo < hi <= len(source):
                node["spelling"] = b"".join(source[lo:hi].split()).decode("latin-1")
    for value in node.values():
        normalize(value, source, path, entry)


def cubin_command(nvcc, arch, contract, image):
    command = [nvcc, "--cubin", "-std=c++17", "-O2", "-arch=" + arch, "--fmad=false", "--ftz=false"]
    for directory in contract["include_dirs"]:
        command += ["-I", directory]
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


def parse_source_program(command, path, source, entry, active_overloads):
    with TemporaryDirectory(prefix="cuda-declarations-") as directory, TemporaryFile() as errors:
        options = command[:-3]
        if active_overloads:
            header = Path(directory) / "intrinsic_declarations.h"
            header.write_text(declarations_header(active_overloads))
            options = [*options, "-include", str(header)]
        with subprocess.Popen([*options, str(path)], stdout=subprocess.PIPE, stderr=errors) as clang:
            program = select_program(source_declarations(iter(clang.stdout), path, source), entry)
            status = clang.wait()
        errors.seek(0)
        if status:
            raise LiftError("environment_failure", "Clang could not collect source-local CUDA definitions",
                            diagnostic=errors.read().decode(errors="replace")[-2000:])
        return program


def parse(request, overloads=()):
    path = Path(request["source"]).resolve()
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == request["source_sha256"],
            "source changed since Bench described it", "input_invalid")
    command = [request["clang"], "-x", "cuda", "--cuda-path=" + request["cuda_path"],
               "--cuda-gpu-arch=" + request["arch"], "--cuda-device-only", "-nocudalib",
               "-Wno-unknown-cuda-version", "-Wno-deprecated-literal-operator", "-std=c++17"]
    for directory in request["include_dirs"]:
        command += ["-I", directory]
    for header in request.get("force_includes", []):
        command += ["-include", header]
    command += ["-fsyntax-only", "-Xclang", "-ast-dump=json", "-Xclang",
                "-ast-dump-filter=" + request["entry"], str(path)]
    active_overloads = ()
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        errors = [line for line in result.stderr.splitlines() if "error:" in line]
        if errors and all("[-Waddress-of-temporary]" in line for line in errors):
            # Some nvcc snapshots use a temporary vector's address within its
            # full expression. Only retry this diagnostic; capture still checks
            # the resulting AST, and Bench independently compiles the source.
            command = [*command[:-3], "-Wno-address-of-temporary", *command[-3:]]
            result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode < 0:
        raise LiftError("environment_failure", "Clang terminated during CUDA parsing",
                        diagnostic=result.stderr[-2000:])
    if result.returncode:
        result, active_overloads = retry_intrinsic_overloads(request, path, command, result, overloads)
    require(result.returncode == 0, "Clang could not parse CUDA", "source_compile_failed",
            diagnostic=result.stderr[-3000:])
    decoder = json.JSONDecoder()
    remaining = result.stdout.lstrip()
    definitions = []
    while remaining:
        node, end = decoder.raw_decode(remaining)
        if node.get("kind") == "FunctionDecl" and node.get("name") == request["entry"]:
            if any(child["kind"] == "CompoundStmt" for child in node.get("inner", [])):
                definitions.append(node)
        remaining = remaining[end:].lstrip()
    require(len(definitions) == 1, "expected exactly one selected CUDA definition", "input_invalid")
    function = definitions[0]
    helpers, records, constants = {}, [], {}
    if may_reference_source_definition(function, source, request["entry"]):
        program = parse_source_program(command, path, source, request["entry"], active_overloads)
        if program is not None:
            function, helpers, records, constants = program
    require(hashlib.sha256(path.read_bytes()).hexdigest() == request["source_sha256"],
            "source changed while Clang parsed it", "input_invalid")
    normalize(function, source, path, request["entry"])
    normalize(helpers, source, path, request["entry"])
    normalize(records, source, path, request["entry"])
    normalize(constants, source, path, request["entry"])
    contract = {key: request[key] for key in ("grid", "block", "shared_mem")}
    contract["parameters"] = [
        {key: parameter[key] for key in ("position", "name", "dtype", "shape", "mode", "kind")}
        for parameter in request["parameters"]
    ]
    return {"function": function, "device_functions": helpers, "records": records,
            "constants": constants, "contract": contract}


def describe_structure(program):
    """Bounded evidence from this parse for diagnosing a failed capture."""
    function = program["function"]
    children = function.get("inner", [])
    body = next((node for node in children if node.get("kind") == "CompoundStmt"), {})
    statements = body.get("inner", [])
    parameters = [node for node in children if node.get("kind") == "ParmVarDecl"]
    calls = []
    control_flow = []
    call_kinds = {"CallExpr", "CXXOperatorCallExpr", "CXXMemberCallExpr", "CXXConstructExpr"}
    control_kinds = {"ForStmt", "WhileStmt", "DoStmt", "CXXForRangeStmt", "IfStmt", "SwitchStmt"}

    def describe_value(node):
        value = {"node_kind": node.get("kind"), "type": node.get("type", {}).get("qualType")}
        if "castKind" in node:
            value["cast_kind"] = node["castKind"]
        return value

    def peel_value(node):
        while node.get("kind") in {"ImplicitCastExpr", "ParenExpr"} and len(node.get("inner", [])) == 1:
            node = node["inner"][0]
        return node

    for position, statement in enumerate(statements[:24]):
        pending = [statement]
        while pending and (len(calls) < 32 or len(control_flow) < 12):
            node = pending.pop()
            operands = node.get("inner", [])
            pending.extend(reversed(operands))
            kind = node.get("kind")
            if kind in control_kinds and len(control_flow) < 12:
                control_flow.append({
                    "statement": position + 1,
                    "node_kind": kind,
                    "children": [
                        {"node_kind": child.get("kind"),
                         "statement_kinds": [item.get("kind") for item in child.get("inner", [])[:24]]}
                        if child.get("kind") == "CompoundStmt" else describe_value(child)
                        for child in operands[:12]
                    ],
                })
            if kind not in call_kinds or len(calls) == 32:
                continue
            record = {"statement": position + 1, **describe_value(node)}
            if kind == "CXXConstructExpr":
                record["constructor"] = node.get("ctorType", {}).get("qualType")
            elif operands:
                reference, *operands = operands
                reference = peel_value(reference)
                declaration = reference.get("referencedDecl", {})
                record["callee"] = declaration.get("name", reference.get("name"))
                record["signature"] = (declaration or reference).get("type", {}).get("qualType")
                if declaration.get("id") in program.get("device_functions", {}):
                    record["definition_available"] = True
                if reference.get("kind") == "MemberExpr" and reference.get("inner"):
                    receiver = peel_value(reference["inner"][0])
                    record["receiver"] = describe_value(receiver)
                    if "referencedDecl" in receiver:
                        record["receiver"]["name"] = receiver["referencedDecl"].get("name")
                if "spelling" in reference:
                    record["source_spelling"] = reference["spelling"][:160]
            record["arguments"] = [describe_value(operand) for operand in operands[:6]]
            calls.append(record)

    return {
        "parameters": [
            {"name": node.get("name"), "type": node.get("type", {}).get("qualType"),
             "canonical_type": node.get("type", {}).get("desugaredQualType")}
            for node in parameters[:24]
        ],
        "statement_count": len(statements),
        "statement_kinds": [node.get("kind") for node in statements[:24]],
        "control_flow": control_flow,
        "calls": calls,
        "device_functions": [
            {"name": node["name"], "signature": node.get("type", {}).get("qualType")}
            for node in list(program.get("device_functions", {}).values())[:16]
        ],
        "records": [
            {"name": node["name"], "fields": [
                {"name": field.get("name"), "type": field.get("type", {}).get("qualType")}
                for field in node.get("inner", []) if field.get("kind") == "FieldDecl"
            ][:16]}
            for node in program.get("records", [])[:16]
        ],
        "constants": [
            {"name": node["name"], "type": node.get("type", {}).get("qualType")}
            for node in list(program.get("constants", {}).values())[:16]
        ],
    }

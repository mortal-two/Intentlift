"""Select and normalize the CUDA definition before running extensions."""
import hashlib
import json
from pathlib import Path
import subprocess
from .errors import require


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
              and all("file" not in p or Path(p["file"]).resolve() == path for p in (begin, end))):
            lo, hi = begin["offset"], end["offset"] + end["tokLen"]
            if 0 <= lo < hi <= len(source):
                node["spelling"] = b"".join(source[lo:hi].split()).decode("latin-1")
    for value in node.values():
        normalize(value, source, path, entry)


def parse(request):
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
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        errors = [line for line in result.stderr.splitlines() if "error:" in line]
        if errors and all("[-Waddress-of-temporary]" in line for line in errors):
            # Some nvcc snapshots use a temporary vector's address within its
            # full expression. Only retry this diagnostic; capture still checks
            # the resulting AST, and Bench independently compiles the source.
            compatible = [*command[:-1], "-Wno-address-of-temporary", command[-1]]
            result = subprocess.run(compatible, capture_output=True, text=True)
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
    require(hashlib.sha256(path.read_bytes()).hexdigest() == request["source_sha256"],
            "source changed while Clang parsed it", "input_invalid")
    function = definitions[0]
    normalize(function, source, path, request["entry"])
    contract = {key: request[key] for key in ("grid", "block", "shared_mem")}
    contract["parameters"] = [
        {key: parameter[key] for key in ("position", "name", "dtype", "shape", "mode")}
        for parameter in request["parameters"]
    ]
    return {"function": function, "contract": contract}


def describe_structure(function):
    """Bounded evidence from this parse for diagnosing a failed capture."""
    body = next((node for node in function.get("inner", []) if node.get("kind") == "CompoundStmt"), {})
    statements = body.get("inner", [])
    calls = []
    kinds = {"CallExpr", "CXXOperatorCallExpr", "CXXMemberCallExpr", "CXXConstructExpr"}

    def describe_value(node):
        value = {"node_kind": node.get("kind"), "type": node.get("type", {}).get("qualType")}
        if "castKind" in node:
            value["cast_kind"] = node["castKind"]
        return value

    for position, statement in enumerate(statements[:24]):
        pending = [statement]
        while pending and len(calls) < 32:
            node = pending.pop()
            operands = node.get("inner", [])
            pending.extend(reversed(operands))
            if node.get("kind") not in kinds:
                continue
            record = {"statement": position + 1, **describe_value(node)}
            if node["kind"] == "CXXConstructExpr":
                record["constructor"] = node.get("ctorType", {}).get("qualType")
            elif operands:
                reference, *operands = operands
                while reference.get("kind") in {"ImplicitCastExpr", "ParenExpr"} and len(reference.get("inner", [])) == 1:
                    reference = reference["inner"][0]
                declaration = reference.get("referencedDecl", {})
                record["callee"] = declaration.get("name", reference.get("name"))
                record["signature"] = declaration.get("type", {}).get("qualType")
                if "spelling" in reference:
                    record["source_spelling"] = reference["spelling"][:160]
            record["arguments"] = [describe_value(operand) for operand in operands[:6]]
            calls.append(record)

    return {"statement_count": len(statements), "statement_kinds": [node.get("kind") for node in statements[:24]],
            "calls": calls}

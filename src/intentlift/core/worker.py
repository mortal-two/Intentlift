"""JSON-only compiler subprocess; executed inside a read-only mount namespace."""
import json
import sys
from .compiler import CUDA_FRONTEND, compile_request, load_registry
from .cuda_input import batch_ingest, cuda_dependencies, discover, ingest, parse
from .errors import LiftError
from .frontend_compat import RULES_FILE, load_overloads
from .frontend_rules import AST_RULES_FILE, load_ast_rules


EXTENSION_ERROR_KINDS = {
    "capability_missing", "extension_invalid", "generated_program_invalid",
    "input_invalid", "boundary_required", "dsl_expression_obstacle",
    "infrastructure_failure", "environment_failure", "source_compile_failed",
}
FRONTEND_ACTIONS = {"parse", "cuda_dependencies", "discover", "ingest", "batch_ingest"}


def main():
    action = None
    try:
        request = json.load(sys.stdin)
        action = request.get("action")
        if action == "parse":
            root = request["extension_root"]
            program, locations = parse(request["input"], load_overloads(root), load_ast_rules(root))
            result = {"ok": True, "parsed": program, "source_locations": locations}
        elif action == "cuda_dependencies":
            result = {"ok": True, "paths": cuda_dependencies(request["input"])}
        elif action == "discover":
            result = {"ok": True, **discover(request["input"], load_ast_rules(request["extension_root"]))}
        elif action == "ingest":
            result = {"ok": True, **ingest(request["input"], load_ast_rules(request["extension_root"]))}
        elif action == "batch_ingest":
            result = {"ok": True, **batch_ingest(request["input"], load_ast_rules(request["extension_root"]))}
        elif action == "inspect":
            registry, pipeline = load_registry(request["extension_root"])
            result = {"ok": True, **registry.describe(), "pipeline": pipeline}
            result["stages"].insert(0, CUDA_FRONTEND)
            result["frontend_compatibility"] = {"file": RULES_FILE, "overloads": load_overloads(request["extension_root"])}
            result["frontend_ast"] = {"file": AST_RULES_FILE, "rules": load_ast_rules(request["extension_root"])}
        else:
            result = {"ok": True, **compile_request(request["parsed"], request["extension_root"])}
    except LiftError as exc:
        result = exc.record()
        if action in FRONTEND_ACTIONS:
            result.setdefault("stage", CUDA_FRONTEND["name"])
        elif not isinstance(exc.kind, str) or exc.kind not in EXTENSION_ERROR_KINDS:
            # Extension diagnostics must not become host control-flow signals.
            result["kind"] = "extension_invalid"
            result["details"]["reported_kind"] = str(exc.kind)
    except Exception as exc:
        kind = "infrastructure_failure" if action in FRONTEND_ACTIONS else "extension_invalid"
        result = LiftError(kind, f"{type(exc).__name__}: {exc}").record()
        if action in FRONTEND_ACTIONS:
            result["stage"] = CUDA_FRONTEND["name"]
    json.dump(result, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()

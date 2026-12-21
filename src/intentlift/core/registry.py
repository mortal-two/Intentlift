"""Representation contracts and registered stages; no product-specific semantics."""
from dataclasses import dataclass
from pathlib import Path
from .errors import LiftError, failure_diagnostic, require


ROUTE_LIMIT = 32


@dataclass(frozen=True)
class Stage:
    name: str
    consumes: str
    produces: str
    run: object


class Registry:
    def __init__(self):
        self.representations = {}
        self.stages = {}
        self.binary = {}
        self.locations = {}
        self.owner = None
        self.route = []
        self.route_truncated = False
        self._active = None
        self._stage = None

    def run_component(self, function, *args, optional=False):
        """Trace the call and allow a structural miss only for optional alternatives."""
        code = getattr(function, "__code__", None)
        component = (Path(code.co_filename).name if code is not None
                     else self.locations.get(f"{id(self.stages)}:{self._stage}"))
        entry = {"stage": self._stage, "component": component,
                 "function": getattr(function, "__name__", type(function).__name__)}
        parent = self._active
        if parent is not None:
            entry["called_by"] = f"{parent['component']}:{parent['function']}"
        if len(self.route) == ROUTE_LIMIT:
            # Preserve the initial dispatch and the latest conversion or failure evidence.
            del self.route[ROUTE_LIMIT // 2]
            self.route_truncated = True
        self.route.append(entry)
        self._active = entry
        try:
            result = function(*args)
        except Exception as exc:
            entry.update(outcome="failed", reason=str(exc)[:240])
            if isinstance(exc, LiftError) and isinstance(exc.kind, str):
                entry["kind"] = exc.kind
                if optional and exc.kind == "capability_missing":
                    entry["outcome"] = "not_applicable"
                    return None
            raise
        finally:
            self._active = parent
        entry["outcome"] = "not_applicable" if result is None else "returned"
        return result

    def first_applicable(self, alternatives):
        """Try ordered alternatives over an input they treat as read-only."""
        for function, args in alternatives:
            result = self.run_component(function, *args, optional=True)
            if result is not None:
                return result
        return None

    def note_route(self, reason):
        if self._active is not None:
            self._active["reason"] = reason

    def decline(self, reason):
        self.note_route(reason)
        return None

    def _add(self, table, name, value):
        require(name not in table, f"duplicate registration: {name}", "extension_invalid")
        table[name] = value
        self.locations[f"{id(table)}:{name}"] = self.owner

    def representation(self, name, verify):
        require(isinstance(name, str) and name and callable(verify), "invalid representation registration", "extension_invalid")
        self._add(self.representations, name, verify)

    def stage(self, name, consumes, produces, run):
        require(all(isinstance(x, str) and x for x in (name, consumes, produces)) and callable(run),
                "invalid stage registration", "extension_invalid")
        self._add(self.stages, name, Stage(name, consumes, produces, run))

    def binary_operator(self, cuda, intent, spelling):
        require(cuda not in self.binary, f"duplicate CUDA operator {cuda}", "extension_invalid")
        self.binary[cuda] = {"intent": intent, "spelling": spelling, "component": self.owner}

    def plan(self, pipeline):
        current = "cuda_ast"
        stages = []
        for name in pipeline:
            require(name in self.stages, f"unregistered stage {name}", "extension_invalid")
            stage = self.stages[name]
            require(stage.consumes == current, f"invalid stage connection at {name}", "extension_invalid")
            require(stage.produces in self.representations, f"missing representation verifier {stage.produces}", "extension_invalid")
            stages.append(stage)
            current = stage.produces
        require(current == "intentdsl_source", "pipeline must produce IntentDSL source", "extension_invalid")
        return stages

    def execute(self, pipeline, value, context):
        for stage in self.plan(pipeline):
            self._stage = stage.name
            try:
                value = self.run_component(stage.run, value, context, self)
                valid = self.representations[stage.produces](value)
                require(valid is not False, f"representation {stage.produces} rejected", "extension_invalid")
            except LiftError as exc:
                exc.details.setdefault("stage", stage.name)
                exc.details.setdefault("component", self.locations[f"{id(self.stages)}:{stage.name}"])
                causes = []
                cause = exc.__cause__
                while isinstance(cause, LiftError) and len(causes) < 8:
                    causes.append(failure_diagnostic(cause.record()))
                    cause = cause.__cause__
                if causes:
                    exc.details.setdefault("causes", causes)
                raise
        return value

    def describe(self):
        return {
            "representations": list(self.representations),
            "stages": [{"name": s.name, "consumes": s.consumes, "produces": s.produces,
                        "component": self.locations[f"{id(self.stages)}:{s.name}"]} for s in self.stages.values()],
            "binary_operators": self.binary,
        }

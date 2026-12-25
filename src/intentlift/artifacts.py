"""Backend artifact contracts shared by the wrapper and runtime adapters."""
from dataclasses import dataclass
import json
from pathlib import Path


class ArtifactError(RuntimeError):
    """A backend cannot provide or load the requested artifact."""


@dataclass(frozen=True)
class Artifact:
    backend: str
    kind: str
    path: Path
    entrypoints: tuple[str, ...] = ()
    runtime: str = "intentlift.runtime"

    def manifest(self):
        return {
            "schema": "intentlift-artifact-1",
            "backend": self.backend,
            "kind": self.kind,
            "path": str(self.path.resolve()),
            "entrypoints": list(self.entrypoints),
            "runtime": self.runtime,
        }

    def write_manifest(self, path):
        destination = Path(path).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.manifest(), ensure_ascii=False, indent=2) + "\n")
        return destination


def read_artifact(path):
    source = Path(path).resolve()
    if source.suffix != ".json":
        return Artifact(backend="triton", kind="intentdsl", path=source)
    try:
        data = json.loads(source.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"invalid Intentlift artifact manifest: {source}: {exc}") from exc
    if data.get("schema") != "intentlift-artifact-1":
        raise ArtifactError(f"unsupported Intentlift artifact manifest schema: {source}")
    required = {"backend", "kind", "path"}
    if not required <= data.keys():
        raise ArtifactError(f"artifact manifest is missing fields: {sorted(required - data.keys())}")
    artifact_path = Path(data["path"])
    if not artifact_path.is_absolute():
        artifact_path = (source.parent / artifact_path).resolve()
    return Artifact(
        backend=str(data["backend"]),
        kind=str(data["kind"]),
        path=artifact_path,
        entrypoints=tuple(str(x) for x in data.get("entrypoints", ())),
        runtime=str(data.get("runtime", "intentlift.runtime")),
    )

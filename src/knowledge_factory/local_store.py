"""Knowledge, memory and flags kept on this computer, for people without a LangSmith account.
It answers the few LangSmith calls the factory makes, so everything above it works the same."""

from __future__ import annotations

import fcntl
import hashlib
import json
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from langsmith.schemas import AgentContext, FileEntry
from langsmith.utils import (
    LangSmithConflictError,
    LangSmithNotFoundError,
    parse_hub_identifier,
)


def _write(path: Path, data: dict) -> None:
    """Replaces the file in one step, so a crash never leaves half of it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


class LocalStore:
    """One folder per level: a file per version, and head.json with the latest version and the tags."""

    def __init__(self, root: Path | None = None):
        from .config import HOME

        self.root = root or HOME / "store"

    @contextmanager
    def _locked(self, name: str):
        folder = self.root / name
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (folder / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield folder

    def _head(self, name: str) -> dict:
        path = self.root / name / "head.json"
        return json.loads(path.read_text()) if path.exists() else {"latest": None, "tags": {}}

    def _files(self, name: str, version: str) -> dict[str, str]:
        path = self.root / name / f"{version}.json"
        if not version.isalnum() or not path.exists():
            raise LangSmithNotFoundError(f"{name}:{version} not found")
        return json.loads(path.read_text())

    def pull_agent(self, identifier: str, *, version: str | None = None) -> AgentContext:
        _, name, _ = parse_hub_identifier(identifier)
        head = self._head(name)
        commit = head["tags"].get(version, version) if version else head["latest"]
        if not commit:
            raise LangSmithNotFoundError(f"{name} not found")
        files = self._files(name, commit)
        return AgentContext(commit_id=uuid.UUID(commit), commit_hash=commit,
                            files={p: FileEntry(content=c) for p, c in files.items()})

    def push_agent(self, identifier: str, *, files: dict, parent_commit: str | None = None) -> str:
        _, name, _ = parse_hub_identifier(identifier)
        with self._locked(name) as folder:
            head = self._head(name)
            if parent_commit and parent_commit != head["latest"]:
                raise LangSmithConflictError(f"{name} changed since it was read")
            new = self._files(name, head["latest"]) if head["latest"] else {}
            for path, entry in files.items():
                if entry is None:
                    new.pop(path, None)
                else:
                    new[path] = entry.content
            commit = hashlib.md5(json.dumps([head["latest"], new], sort_keys=True).encode()).hexdigest()
            _write(folder / f"{commit}.json", new)
            _write(folder / "head.json", {**head, "latest": commit})
        return str(folder / f"{commit}.json")

    def _get_settings(self) -> SimpleNamespace:
        return SimpleNamespace(tenant_handle="local")

    def _create_commit_tags(self, owner_and_name: str, commit_id: str, tags: list[str]) -> None:
        name = owner_and_name.split("/", 1)[1]
        with self._locked(name) as folder:
            head = self._head(name)
            head["tags"].update(dict.fromkeys(tags, uuid.UUID(commit_id).hex))
            _write(folder / "head.json", head)

    def create_run(self, *, id, name, project_name, inputs, start_time, extra=None, **_) -> None:
        with self._locked("flags") as folder, (folder / "flags.jsonl").open("a") as f:
            f.write(json.dumps({"id": str(id), "name": name, "project": project_name, "inputs": inputs,
                                "start_time": start_time.isoformat(), "extra": extra or {}}) + "\n")

    def list_runs(self, *, project_name: str, start_time: datetime | None = None, **_) -> list[SimpleNamespace]:
        path = self.root / "flags" / "flags.jsonl"
        rows = map(json.loads, path.read_text().splitlines()) if path.exists() else ()
        runs = [SimpleNamespace(**{**r, "start_time": datetime.fromisoformat(r["start_time"]).astimezone(UTC)})
                for r in rows if r["project"] == project_name]
        return [r for r in runs if start_time is None or r.start_time >= start_time]

    def list_feedback(self, **_) -> list:
        return []

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest

from scripts.ci.pytest_execution_policy import REAL_MODEL_FIXTURES

DESTINATION_ENV: Final = "OFFSHORE_DL_OWNERSHIP_COLLECTION"
PID_ENV: Final = "OFFSHORE_DL_OWNERSHIP_COLLECTION_PID"


class CollectionObserver:
    def __init__(self, destination: Path) -> None:
        self.destination = destination
        self.selected: list[str] = []
        self.deselected: list[str] = []
        self.collection_errors: list[str] = []
        self.models: list[str] = []
        self.subtests: list[dict[str, object]] = []
        self.finished = False

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if isinstance(report, pytest.SubtestReport):
            self.subtests.append({
                "node_id": report.nodeid,
                "outcome": report.outcome,
                "when": report.when,
                "context": {
                    "message": report.context.msg,
                    "parameters": dict(report.context.kwargs),
                },
            })

    def pytest_deselected(self, items: Sequence[pytest.Item]) -> None:
        self.deselected.extend(item.nodeid for item in items)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            self.collection_errors.append(report.nodeid)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.selected = [item.nodeid for item in session.items]
        self.models = [
            item.nodeid
            for item in session.items
            if item.get_closest_marker("real_weights") is not None
            or (
                isinstance(item, pytest.Function)
                and REAL_MODEL_FIXTURES.intersection(item.fixturenames)
            )
        ]
        self.finished = True

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        del session
        errors: list[str] = []
        manifest_hash: str | None = None
        manifest = os.environ.get("PARTITION_MANIFEST")
        if manifest:
            try:
                manifest_hash = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
            except OSError as error:
                errors.append(f"cannot read selection manifest: {error}")
        else:
            errors.append("PARTITION_MANIFEST is absent")
        payload = {
            "schema_version": 1,
            "origin": "same-measurement",
            "source_sha": os.environ.get("OWNERSHIP_SOURCE_SHA"),
            "source_tree": os.environ.get("OWNERSHIP_SOURCE_TREE"),
            "selection_manifest_sha256": manifest_hash,
            "selected_node_ids": sorted(self.selected),
            "deselected_node_ids": sorted(self.deselected),
            "collection_error_nodes": sorted(self.collection_errors),
            "collection_errors": len(self.collection_errors),
            "model_required_node_ids": sorted(self.models),
            "collection_finished": self.finished,
            "pytest_exit_code": int(exitstatus),
            "binding_errors": errors,
            "subtest_reports": self.subtests,
        }
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        with self.destination.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def pytest_configure(config: pytest.Config) -> None:
    destination = os.environ.get(DESTINATION_ENV)
    if not destination:
        return
    process = str(os.getpid())
    owner = os.environ.setdefault(PID_ENV, process)
    if owner != process:
        return
    config.pluginmanager.register(CollectionObserver(Path(destination)), "ownership-observer")

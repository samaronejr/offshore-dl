from __future__ import annotations

from offshore_dl.analysis.fkmad_confirmatory_evidence import (
    normal_hydrate_errors,
    per_class_from_confusion,
)
from tests.fkmad_confirmatory_fixtures import confusion


def test_confusion_helpers_derive_per_class_and_normal_hydrate_counts() -> None:
    metrics = {"confusion_matrix": confusion(4, 2), "class_labels": list(range(10))}

    per_class = per_class_from_confusion(metrics)
    nh = normal_hydrate_errors(metrics)

    assert per_class[0]["class_id"] == 0
    assert per_class[0]["support"] == 54
    assert nh["normal_as_hydrate"] == 4
    assert nh["hydrate_as_normal"] == 2
    assert nh["bidirectional_errors"] == 6

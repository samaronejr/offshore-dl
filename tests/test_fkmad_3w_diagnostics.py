import numpy as np

from offshore_dl.analysis import fkmad_3w_diagnostics as diag


def test_per_class_metrics_from_confusion_matrix():
    confusion = np.array([[8, 2], [1, 9]])

    rows = diag.per_class_metrics(confusion)

    assert rows[0]["support"] == 10
    assert rows[0]["false_negative"] == 2
    assert rows[0]["false_positive"] == 1
    assert round(rows[0]["recall"], 6) == 0.8


def test_top_confusion_pairs_excludes_diagonal_and_sorts():
    confusion = np.array([[8, 2, 4], [3, 9, 1], [0, 5, 7]])

    pairs = diag.top_confusion_pairs(confusion, top_n=2)

    assert [(p["true_class"], p["predicted_class"], p["count"]) for p in pairs] == [
        (2, 1, 5),
        (0, 2, 4),
    ]


def test_confidence_summary_counts_high_confidence_errors():
    payload = {
        "test_targets": [0, 1, 1],
        "test_predictions": [0, 0, 1],
        "test_probabilities": [[0.8, 0.2], [0.95, 0.05], [0.1, 0.9]],
    }

    summary = diag.confidence_summary(payload)

    assert summary["available"] is True
    assert summary["high_confidence_error_count_ge_0_9"] == 1
    assert summary["accuracy_from_predictions"] == 2 / 3


def test_normal_hydrate_slice_defaults_to_classes_zero_and_eight():
    confusion = np.zeros((10, 10), dtype=int)
    confusion[0, 8] = 4
    confusion[8, 0] = 2
    confusion[0, 0] = 6
    confusion[8, 8] = 8

    out = diag.binary_boundary_slice(confusion)

    assert out["normal_as_hydrate"] == 4
    assert out["hydrate_as_normal"] == 2
    assert out["bidirectional_errors"] == 6

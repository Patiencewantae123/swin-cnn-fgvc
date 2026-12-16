"""verify.py accepts a genuine run record and catches edited results, logs and predictions."""

import json
import shutil

import numpy as np
import pytest
from conftest import FAST

import train
import verify
from evaluation.metrics import classification_metrics, confusion_matrix
from scripts import export_record


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory, tiny_cub):
    out = tmp_path_factory.mktemp("run") / "swin_cnn"
    train.main(["--dataset", "cub", "--data-source", tiny_cub, "--output-dir", str(out), "--epochs", "2",
                "--val-fraction", "0.34", *FAST])
    return out


@pytest.fixture
def record(tmp_path, finished_run):
    dest = tmp_path / "record"
    export_record.main([str(finished_run), "--to", str(dest)])
    return dest


def verify_record(record, tiny_cub, *extra):
    report = tmp = record.parent / "report.md"
    code = verify.main([str(record), "--data-source", tiny_cub, "--report", str(tmp), *extra])
    rows = [line.split(" | ") for line in report.read_text(encoding="utf-8").splitlines()[2:]]
    return code, {(r[0].strip("| "), r[1]) for r in rows}


def statuses(rows, check):
    return {status for name, status in rows if name == check}


def reseal(record):
    """Update MANIFEST.json after an edit, as someone hiding the edit would."""
    manifest = json.loads((record / "MANIFEST.json").read_text(encoding="utf-8"))
    for rel in manifest["files"]:
        manifest["files"][rel]["sha256"] = verify.sha256_file(record / rel)
    (record / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_genuine_record_passes_every_check(record, finished_run, tiny_cub):
    code, rows = verify_record(record, tiny_cub, "--checkpoint", str(finished_run / "best.pth"), "--recompute", "all")
    assert code == 0
    for check in ("files", "code", "protocol", "selection", "training", "splits", "test set", "metrics", "tables",
                  "weights"):
        assert statuses(rows, check) == {"PASS"}, (check, rows)
    assert not (record / "best.pth").exists() and not (record / "last.pth").exists()


def test_record_is_never_overwritten(record, finished_run):
    with pytest.raises(SystemExit):
        export_record.main([str(finished_run), "--to", str(record)])


def test_edited_metric_is_caught_even_with_a_resealed_manifest(record, tiny_cub):
    for name in ("test/metrics.json", "test_metrics.json"):
        data = json.loads((record / name).read_text(encoding="utf-8"))
        heads = data["metrics"]["heads"] if name == "test_metrics.json" else data["heads"]
        heads["logits"]["top1"] += 25.0
        (record / name).write_text(json.dumps(data), encoding="utf-8")
    code, rows = verify_record(record, tiny_cub)
    assert code == 1 and "FAIL" in statuses(rows, "files")
    reseal(record)
    code, rows = verify_record(record, tiny_cub)
    assert code == 1 and statuses(rows, "files") == {"PASS"}
    assert "FAIL" in statuses(rows, "metrics") and "FAIL" in statuses(rows, "tables")


def test_edited_training_log_is_caught(record, tiny_cub):
    lines = (record / "steps.csv").read_text(encoding="utf-8").splitlines()
    cells = lines[1].split(",")
    cells[3] = f"{float(cells[3]) * 0.5:.5f}"  # halve the first step's loss
    lines[1] = ",".join(cells)
    (record / "steps.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    reseal(record)
    code, rows = verify_record(record, tiny_cub)
    assert code == 1 and statuses(rows, "training") == {"FAIL"}


def test_consistently_forged_predictions_are_caught_by_the_weights(record, finished_run, tiny_cub):
    # Make every prediction correct and rewrite every derived file to match
    path = record / "test" / "predictions.npz"
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    labels = arrays["labels"]
    for head in ("logits", "local_logits"):
        forged = np.zeros_like(arrays[head], dtype=np.float32)
        forged[np.arange(len(labels)), labels] = 8.0
        arrays[head] = forged.astype(np.float16)
    np.savez_compressed(path, **arrays)
    metrics = json.loads((record / "test" / "metrics.json").read_text(encoding="utf-8"))
    for head in ("logits", "local_logits"):
        metrics["heads"][head] = classification_metrics(arrays[head].astype(np.float32), labels)
    metrics.pop("per_category", None)
    (record / "test" / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    test = json.loads((record / "test_metrics.json").read_text(encoding="utf-8"))
    test["metrics"] = metrics
    (record / "test_metrics.json").write_text(json.dumps(test), encoding="utf-8")
    k = arrays["logits"].shape[1]
    np.savetxt(record / "test" / "confusion.csv", confusion_matrix(labels, labels, k), fmt="%d", delimiter=",")
    rows = (record / "test" / "per_class.csv").read_text(encoding="utf-8").splitlines()
    rows = [rows[0]] + [",".join(r.split(",")[:3] + ["100.00"]) for r in rows[1:]]
    (record / "test" / "per_class.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    reseal(record)

    code, rows = verify_record(record, tiny_cub)  # without the weights, the forgery is self-consistent
    assert statuses(rows, "metrics") == {"PASS"} and statuses(rows, "tables") == {"PASS"}
    code, rows = verify_record(record, tiny_cub, "--checkpoint", str(finished_run / "best.pth"), "--recompute", "all")
    assert code == 1 and "FAIL" in statuses(rows, "weights")


def test_unknown_checkpoint_is_caught(record, finished_run, tiny_cub, tmp_path):
    other = tmp_path / "other.pth"
    shutil.copy(finished_run / "last.pth", other)
    code, rows = verify_record(record, tiny_cub, "--checkpoint", str(other))
    assert code == 1 and "FAIL" in statuses(rows, "weights")


def test_redacted_record_discloses_local_details_and_still_verifies(tmp_path, finished_run, tiny_cub):
    dest = tmp_path / "redacted"
    export_record.main([str(finished_run), "--to", str(dest), "--redact-local"])
    text = (dest / "config.json").read_text(encoding="utf-8")
    assert str(finished_run).replace("\\", "/") not in text.replace("\\\\", "/") and "+cpu" not in text
    manifest = json.loads((dest / "MANIFEST.json").read_text(encoding="utf-8"))
    changed = {c["field"] for c in manifest["redactions"]["config.json"]["changes"]}
    assert {"args.output_dir", "args.data_source"} <= changed
    assert manifest["redactions"]["config.json"]["original_sha256"] == verify.sha256_file(finished_run / "config.json")
    code, rows = verify_record(dest, tiny_cub, "--checkpoint", str(finished_run / "best.pth"), "--recompute", "4")
    assert code == 0 and ("files", "NOTE") in rows
    for check in ("protocol", "selection", "training", "splits", "test set", "metrics", "tables", "weights"):
        assert statuses(rows, check) == {"PASS"}, (check, rows)


def test_redaction_of_a_result_field_is_caught(record, tiny_cub):
    manifest = json.loads((record / "MANIFEST.json").read_text(encoding="utf-8"))
    manifest["redactions"] = {"test/metrics.json": {"original_sha256": "0" * 64,
                                                    "changes": [{"field": "heads.logits.top1", "change": "rounded"}]}}
    (record / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    code, rows = verify_record(record, tiny_cub)
    assert code == 1 and "FAIL" in statuses(rows, "files")

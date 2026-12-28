"""Offline dashboard checks on a copy of the app with synthetic result files."""

import csv
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
MODELS = ("bulbul:v3", "bulbul:v4-flash")
LANGUAGES = ("bn-IN", "te-IN")


def write_numeric_files(folder, records):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation.json").write_text(json.dumps({"records": records}), encoding="utf-8")
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(
            record | {
                key: ", ".join(record[key]) or "-" for key in ("reference_entities", "hypothesis_entities")
            }
            for record in records
        )


@pytest.fixture
def project(tmp_path):
    (tmp_path / "dashboard").mkdir()
    shutil.copy(APP, tmp_path / "dashboard" / "app.py")
    pairs = [(model, language) for model in MODELS for language in LANGUAGES]
    pilot = [
        {
            "id": f"{language}-pilot", "language": language, "model": model, "speaker": "s", "speaker_verified": True,
            "prompt": "₹5", "transcript": "₹5", "tts_ok": True, "stt_ok": True, "tts_latency_ms": 10.0,
            "stt_latency_ms": 20.0, "detected_language": language, "cer": 0.5, "wer": 0.25, "audio_file": None,
        }
        for model, language in pairs
    ]
    pilot_dir = tmp_path / "outputs" / "multilingual_9lang_v3_v4_pilot"
    pilot_dir.mkdir(parents=True)
    (pilot_dir / "results.json").write_text(json.dumps(pilot), encoding="utf-8")

    # Only the last record, v4-flash in Telugu, loses its amount.
    records = [
        {
            "id": f"{language}-pilot", "model": model, "language": language, "cer": 0.5, "wer": 0.25,
            "precision": float(ok), "recall": float(ok), "f1": float(ok), "exact_match": ok,
            "reference_entities": {"INR:5": 1}, "hypothesis_entities": {"INR:5": 1} if ok else {},
        }
        for (model, language), ok in zip(pairs, (True, True, True, False))
    ]
    write_numeric_files(tmp_path / "outputs" / "numeric_preservation_day5", records)
    return tmp_path


def run(project):
    app = AppTest.from_file(str(project / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert [element.value for element in app.subheader][-1] == "Run Details"
    return app


def metrics(app):
    return {metric.label: metric.value for metric in app.metric}


def chart_specs(app):
    return [json.loads(chart.proto.spec) for chart in app.get("vega_lite_chart")]


def test_numeric_section_shows_the_scores_in_the_files(project):
    app = run(project)

    assert not app.warning
    values = metrics(app)
    assert values["Rows Shown"] == "4"
    assert [values[f"Numeric {name}"] for name in ("Precision", "Recall", "Entity F1")] == ["0.7500"] * 3
    assert values["Exact Match Rate"] == "75.0%"
    summary = next(table.value for table in app.dataframe if "exact_matches" in table.value)
    assert dict(zip(summary["model"], summary["f1"])) == {"bulbul:v3": 1.0, "bulbul:v4-flash": 0.5}
    details = next(table.value for table in app.dataframe if "predicted_entities" in table.value)
    assert list(details["predicted_entities"]) == ["INR:5", "INR:5", "INR:5", "-"]


def test_every_chart_groups_bars_by_model(project):
    specs = chart_specs(run(project))

    assert len(specs) == 5
    for spec in specs:
        assert spec["encoding"]["color"]["field"] == "model"
        assert spec["encoding"]["xOffset"]["field"] == "model"


def test_filters_apply_to_numeric_results(project):
    app = run(project)
    app.sidebar.multiselect[0].set_value(["bulbul:v4-flash"]).run()
    assert metrics(app)["Numeric Entity F1"] == "0.5000"

    app.sidebar.multiselect[0].set_value([]).run()
    assert not app.exception
    assert len(app.info) == 1


@pytest.mark.parametrize("name", ["evaluation.json", "summary.csv"])
@pytest.mark.parametrize("content", [None, "", "{broken", "[]", '{"records": [{"id": "x"}]}'])
def test_one_unusable_file_warns_and_the_other_is_used(project, name, content):
    path = project / "outputs" / "numeric_preservation_day5" / name
    path.unlink() if content is None else path.write_text(content, encoding="utf-8")

    app = run(project)

    assert len(app.warning) == 1
    assert name in app.warning[0].value
    assert metrics(app)["Numeric Entity F1"] == "0.7500"


def test_dashboard_works_without_numeric_files(project):
    shutil.rmtree(project / "outputs" / "numeric_preservation_day5")

    app = run(project)

    assert len(app.warning) == 2
    assert metrics(app)["Rows Shown"] == "4"
    assert "Numeric Entity F1" not in metrics(app)


def test_differing_files_are_reported(project):
    path = project / "outputs" / "numeric_preservation_day5" / "summary.csv"
    text = path.read_text(encoding="utf-8-sig")
    path.write_text(text.replace("0.0,0.0,0.0,False", "1.0,1.0,1.0,True"), encoding="utf-8")

    app = run(project)

    assert "different results" in app.warning[0].value
    assert metrics(app)["Numeric Entity F1"] == "0.7500"

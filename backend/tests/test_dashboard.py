"""Offline dashboard checks on a copy of the app with synthetic result files."""

import csv
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from app.metrics.schema import EvaluationRecord, save_records
from scripts import run_phase1_fixtures

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "dashboard" / "app.py"
SCHEMA = Path("backend") / "app" / "metrics" / "schema.py"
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

    # One record without charts or banners keeps the Phase 1 section out of the checks of the other sections.
    (tmp_path / SCHEMA).parent.mkdir(parents=True)
    shutil.copy(ROOT / SCHEMA, tmp_path / SCHEMA)
    save_records(phase1_dir(tmp_path) / "run.json", [phase1_record()])
    return tmp_path


def phase1_dir(project):
    return project / "outputs" / "phase1_integrations"


def phase1_record(product="saaras", metrics=None, mode="imported", **changes):
    return EvaluationRecord(
        **{
            "product": product, "capability": "c", "input_id": "P1", "language": "hi-IN", "evaluation_type": "t",
            "metrics": metrics or {}, "status": "completed", "evidence_path": None, "mode": mode,
        }
        | changes
    )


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


def test_phase1_without_records_shows_a_banner(project):
    shutil.rmtree(phase1_dir(project))

    app = run(project)

    assert ["No Phase 1" in info.value for info in app.info] == [True]
    assert not app.warning
    assert not app.radio
    assert metrics(app)["Numeric Entity F1"] == "0.7500"


def test_phase1_shows_the_saved_records(project):
    (phase1_dir(project) / "run.json").unlink()
    records = run_phase1_fixtures.run(phase1_dir(project))

    app = run(project)

    assert not app.warning
    assert any("Source: OFFLINE FIXTURE" in element.value for element in app.markdown)
    values = metrics(app)
    prism = [record.metrics["route"] for record in records if record.product == "prism"]
    f1 = [r.metrics["numeric_f1"] for r in records if r.product == "mayura" and r.metrics]
    assert {name: values[name] for name in ("Translations", "Failed Translations", "Translation Numeric F1")} == {
        "Translations": "3", "Failed Translations": "1", "Translation Numeric F1": f"{sum(f1) / 3:.4f}"
    }
    assert [values[f"{name} Jobs"] for name in ("Completed", "Partially Completed", "Failed")] == ["3", "0", "1"]
    assert (values["Date Accuracy"], values["Amount Accuracy"]) == ("1.0000", "0.5000")
    assert values["Total Decisions"] == str(len(prism))
    assert [values[name] for name in ("Auto-pass", "Human Review", "Fail")] == [
        str(prism.count(name)) for name in ("auto_pass", "human_review", "fail")
    ]
    examples = next(table.value for table in app.dataframe if "translated_text" in table.value)
    assert set(examples["translated_text"]) == {text for text, *_ in run_phase1_fixtures.TRANSLATIONS.values()}
    for spec in chart_specs(app)[5:7]:
        assert spec["encoding"]["y"].get("stack") in (None, False)


def test_phase1_never_combines_modes(project):
    scores = {"live": 1.0, "offline_fixture": 0.0, "imported": 0.5}
    save_records(
        phase1_dir(project) / "run.json",
        [phase1_record("mayura", {"numeric_f1": score}, mode) for mode, score in scores.items()],
    )
    app = run(project)

    assert app.radio[0].options == ["LIVE", "OFFLINE FIXTURE", "IMPORTED"]
    for mode, score in scores.items():
        app.radio[0].set_value(mode).run()
        assert not app.exception
        assert metrics(app)["Translations"] == "1"
        assert metrics(app)["Translation Numeric F1"] == f"{score:.4f}"


def test_phase1_skips_malformed_files_only(project):
    (phase1_dir(project) / "broken.json").write_text("[{}]", encoding="utf-8")

    app = run(project)

    assert len(app.warning) == 1
    assert "broken.json: record 0: missing fields" in app.warning[0].value
    assert any("Source: IMPORTED" in element.value for element in app.markdown)


@pytest.mark.parametrize(
    "product, unusable",
    [("mayura", {"numeric_f1": "high"}), ("document_ai", {"fields": [1]}), ("prism", {"answer": [1], "route": 5})],
)
def test_phase1_unexpected_metrics_do_not_break_the_dashboard(project, product, unusable):
    save_records(phase1_dir(project) / "run.json", [phase1_record(product, unusable)])
    run(project)


def test_phase1_evidence_outside_the_folder_is_not_read(project):
    (project / "private.json").write_text('{"source_text": "private"}', encoding="utf-8")
    record = phase1_record("mayura", {"numeric_f1": 1.0}, evidence_path="../../private.json")
    save_records(phase1_dir(project) / "run.json", [record])

    examples = next(table.value for table in run(project).dataframe if "source_text" in table.value)

    assert examples["source_text"].isna().all()


def phase2_dir(project):
    return project / "outputs" / "phase2_integrations"


def token_factory_record(model, mode="live", status="completed", **metrics):
    return phase1_record("token_factory", {"model": model, **metrics}, mode, status=status)


def test_phase2_without_records_only_shows_a_note(project):
    app = run(project)

    assert "Phase 2 Integrations" in [element.value for element in app.subheader]
    assert ["No Phase 2" in caption.value for caption in app.caption].count(True) == 1
    assert len(app.radio) == 1


def test_phase2_compares_models_and_transcriptions(project):
    evidence = {"text": "answer", "reference": "r", "transcript": "t"}
    (phase2_dir(project) / "evidence").mkdir(parents=True)
    (phase2_dir(project) / "evidence" / "1.json").write_text(json.dumps(evidence), encoding="utf-8")
    dictation = {
        "model": "d", "latency_ms": 90.0, "wer": 0.25, "cer": 0.125, "numeric_f1": 1.0, "text_wer": 0.5,
        "text_cer": 0.5, "text_numeric_f1": 0.0, "degraded": None,
    }
    save_records(
        phase2_dir(project) / "run.json",
        [
            token_factory_record("a", latency_ms=100.0, numeric_f1=1.0, usage={"total_tokens": 7}),
            token_factory_record("b", latency_ms=300.0, numeric_f1=0.5, usage=None),
            token_factory_record("c", status="failed", latency_ms=5.0, error_kind="rate_limit"),
            phase1_record("dictate", dictation, "live", evidence_path="evidence/1.json"),
        ],
    )

    app = run(project)

    assert not app.warning
    values = metrics(app)
    assert [values[name] for name in ("Completions", "Failed Completions", "Models Compared")] == ["2", "1", "2"]
    assert values["Completion Numeric F1"] == "0.7500"
    assert [values[f"Dictate {name}"] for name in ("WER", "CER", "Numeric F1")] == ["0.2500", "0.1250", "1.0000"]
    models = next(table.value for table in app.dataframe if "total_tokens" in table.value)
    assert list(models["model"]) == ["a", "b", "c"]
    assert list(models["status"]) == ["completed", "completed", "failed"]
    assert list(models["latency_ms"]) == [100.0, 300.0, 5.0]
    dictations = next(table.value for table in app.dataframe if "text_wer" in table.value)
    assert (dictations["transcript"][3], dictations["text_wer"][3]) == ("t", 0.5)


def test_phase2_never_combines_modes(project):
    scores = {"live": 1.0, "offline_fixture": 0.0}
    save_records(
        phase2_dir(project) / "run.json",
        [token_factory_record("a", mode, latency_ms=1.0, numeric_f1=score) for mode, score in scores.items()],
    )
    app = run(project)

    assert app.radio[1].options == ["LIVE", "OFFLINE FIXTURE"]
    for mode, score in scores.items():
        app.radio[1].set_value(mode).run()
        assert not app.exception
        assert (metrics(app)["Completions"], metrics(app)["Completion Numeric F1"]) == ("1", f"{score:.4f}")
        # The Phase 1 source is chosen separately.
        assert app.radio[0].value == "imported"


@pytest.mark.parametrize("product", ["token_factory", "dictate"])
@pytest.mark.parametrize("unusable", [{}, {"model": 5, "usage": [1], "latency_ms": "slow", "wer": "x"}])
def test_phase2_unexpected_metrics_do_not_break_the_dashboard(project, product, unusable):
    save_records(phase2_dir(project) / "run.json", [phase1_record(product, unusable)])
    run(project)


def test_phase2_skips_malformed_files_only(project):
    phase2_dir(project).mkdir()
    (phase2_dir(project) / "broken.json").write_text("[{}]", encoding="utf-8")

    app = run(project)

    assert ["Phase 2 file skipped: broken.json" in warning.value for warning in app.warning] == [True]


def phase3_dir(project):
    return project / "outputs" / "phase3_integrations"


def voice_record(mode="live", status="completed", evidence_path=None, **metrics):
    return phase1_record("voice_agents", metrics, mode, status=status, evidence_path=evidence_path)


def test_phase3_without_records_only_shows_a_note(project):
    app = run(project)

    assert "Phase 3 Integrations" in [element.value for element in app.subheader]
    assert ["No Phase 3" in caption.value for caption in app.caption].count(True) == 1
    assert len(app.radio) == 1


def test_phase3_separates_session_success_from_preservation(project):
    (phase3_dir(project) / "evidence").mkdir(parents=True)
    evidence = {"user_transcript": "heard", "agent_transcript": "said"}
    (phase3_dir(project) / "evidence" / "1.json").write_text(json.dumps(evidence), encoding="utf-8")
    expected = {"DATE:12-25": 1, "INR:1499": 1}
    save_records(
        phase3_dir(project) / "run.json",
        [
            voice_record(
                evidence_path="evidence/1.json", interaction_id="i1", latency_ms=1000.0, numeric_precision=1.0,
                numeric_recall=0.5, numeric_f1=0.6667, numeric_exact_match=False, expected_entities=expected,
                preserved_entities={"INR:1499": 1}, missing_entities={"DATE:12-25": 1}, unexpected_entities={},
            ),
            voice_record(interaction_id="i2", latency_ms=2000.0, expected_entities=expected, not_scored="mixed up"),
            voice_record(status="failed", latency_ms=None, expected_entities=expected, error_kind="timeout"),
        ],
    )

    app = run(project)

    assert not app.warning
    values = metrics(app)
    assert [values[name] for name in ("Voice Sessions", "Completed Sessions", "Failed Sessions")] == ["3", "2", "1"]
    assert values["Mean Reply Latency"] == "1500 ms"
    assert [values[f"Voice Numeric {name}"] for name in ("Precision", "Recall", "F1")] == ["1.0000", "0.5000", "0.6667"]
    assert values["Voice Exact-Match Rate"] == "0.0%"
    table = next(table.value for table in app.dataframe if "agent_transcript" in table.value).reset_index(drop=True)
    assert (table["user_transcript"][0], table["agent_transcript"][0]) == ("heard", "said")
    assert (table["preserved_entities"][0], table["missing_entities"][0]) == ("INR:1499", "DATE:12-25")
    assert set(table["expected_entities"]) == {"DATE:12-25, INR:1499"}
    assert list(table["status"]) == ["completed", "completed", "failed"]
    assert table["error_kind"][2] == "timeout"


def test_phase3_never_combines_modes_and_ignores_the_filters(project):
    scores = {"live": 1.0, "offline_fixture": 0.0}
    save_records(
        phase3_dir(project) / "run.json",
        [voice_record(mode, numeric_f1=score, numeric_exact_match=score == 1.0) for mode, score in scores.items()],
    )
    save_records(phase2_dir(project) / "run.json", [token_factory_record("a", latency_ms=1.0, numeric_f1=1.0)])
    app = run(project)
    app.sidebar.multiselect[1].set_value(["te-IN"]).run()

    assert app.radio[2].options == ["LIVE", "OFFLINE FIXTURE"]
    for mode, score in scores.items():
        app.radio[2].set_value(mode).run()
        assert not app.exception
        assert (metrics(app)["Voice Sessions"], metrics(app)["Voice Numeric F1"]) == ("1", f"{score:.4f}")
        assert metrics(app)["Voice Exact-Match Rate"] == f"{score:.1%}"
        assert [radio.value for radio in app.radio[:2]] == ["imported", "live"]
        assert metrics(app)["Completions"] == "1"


@pytest.mark.parametrize(
    "unusable", [{}, {"latency_ms": "slow", "expected_entities": [1]}, {"preserved_entities": {"a": "b"}}]
)
def test_phase3_unexpected_metrics_do_not_break_the_dashboard(project, unusable):
    save_records(phase3_dir(project) / "run.json", [voice_record(**unusable)])
    run(project)


@pytest.mark.parametrize("content", ["[{}]", "{broken", ""])
def test_phase3_skips_malformed_files_only(project, content):
    save_records(phase3_dir(project) / "run.json", [voice_record(numeric_f1=1.0)])
    (phase3_dir(project) / "broken.json").write_text(content, encoding="utf-8")

    app = run(project)

    assert ["Phase 3 file skipped: broken.json" in warning.value for warning in app.warning] == [True]
    assert metrics(app)["Voice Sessions"] == "1"

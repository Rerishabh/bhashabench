import importlib.util
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "outputs" / "multilingual_9lang_v3_v4_pilot"
PILOT_JSON = PILOT_DIR / "results.json"
NUMERIC_DIR = ROOT / "outputs" / "numeric_preservation_day5"
NUMERIC_JSON = NUMERIC_DIR / "evaluation.json"
NUMERIC_CSV = NUMERIC_DIR / "summary.csv"
NUMERIC_SCORES = ["precision", "recall", "f1"]
NUMERIC_COLUMNS = [
    "id", "language", "model", "reference_entities", "hypothesis_entities", "exact_match", *NUMERIC_SCORES, "cer", "wer"
]

PHASE1_DIR = ROOT / "outputs" / "phase1_integrations"
PHASE2_DIR = ROOT / "outputs" / "phase2_integrations"
PHASE3_DIR = ROOT / "outputs" / "phase3_integrations"
SCHEMA_FILE = ROOT / "backend" / "app" / "metrics" / "schema.py"
MODE_LABELS = {"live": "LIVE", "offline_fixture": "OFFLINE FIXTURE", "imported": "IMPORTED"}

st.set_page_config(page_title="BhashaBench — Multilingual TTS/STT Eval", layout="wide")
st.title("BhashaBench — Day 4 Multilingual Pilot Dashboard")
st.caption("Reads local benchmark outputs directly from outputs/ (0 API calls, no .env required).")

if not PILOT_JSON.exists():
    st.error(f"Results file not found: {PILOT_JSON}")
    st.stop()

rows = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
df = pd.DataFrame(rows)


def classify_status(row: pd.Series) -> str:
    if not row.get("speaker_verified", False):
        return "skipped"
    if row.get("tts_ok") is True and row.get("stt_ok") is True:
        return "passed"
    return "failed"


df["run_status"] = df.apply(classify_status, axis=1)


def model_bar_chart(frame: pd.DataFrame, value: str, label: str) -> None:
    """Draw one bar per model, side by side, for each language."""
    st.bar_chart(frame, x="language", y=value, color="model", stack=False, x_label="Language", y_label=label)


def format_entities(entities: dict) -> str:
    return ", ".join(f"{key}" + (f" x{count}" if count > 1 else "") for key, count in sorted(entities.items())) or "-"


def read_numeric_json() -> pd.DataFrame:
    frame = pd.DataFrame(json.loads(NUMERIC_JSON.read_text(encoding="utf-8"))["records"])
    for column in ("reference_entities", "hypothesis_entities"):
        frame[column] = frame[column].map(format_entities)
    return frame


def load_numeric(path: Path, reader) -> pd.DataFrame | None:
    """Read and check a numeric evaluation file; warn and return None if it cannot be used."""
    try:
        frame = reader()[NUMERIC_COLUMNS]
        for column in (*NUMERIC_SCORES, "cer", "wer"):
            frame = frame.assign(**{column: pd.to_numeric(frame[column])})
        if frame.empty or frame[NUMERIC_SCORES].isna().any(axis=None) or frame["exact_match"].dtype != bool:
            raise ValueError("no records, or invalid scores")
    except FileNotFoundError:
        problem = "was not found"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        problem = "could not be read"
    else:
        return frame
    st.warning(
        f"{path.relative_to(ROOT).as_posix()} {problem}. "
        "To regenerate it offline, run: python backend/scripts/evaluate_numeric_day5.py"
    )
    return None


def load_schema():
    """Load the schema by path: this script is also named ``app``, which hides the backend package."""
    spec = importlib.util.spec_from_file_location("bhashabench_schema", SCHEMA_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_integrations(folder: Path, phase: str) -> pd.DataFrame:
    """Read every records file of a phase; warn about and skip files that break the schema."""
    rows = []
    paths = sorted(folder.glob("*.json"))
    schema = load_schema() if paths else None
    for path in paths:
        try:
            rows += [{"file": path.name, **record.to_dict()} for record in schema.load_records(path)]
        except schema.EvaluationRecordError as error:
            st.warning(f"{phase} file skipped: {error}")
        except OSError:
            st.warning(f"{phase} file skipped: {path.name} could not be read")
    return pd.DataFrame(rows)


def metric_columns(records: pd.DataFrame, *names: str) -> pd.DataFrame:
    """Add numeric metrics as columns; an absent or invalid value becomes empty, not zero."""
    return records.assign(
        **{
            name: pd.to_numeric(
                pd.Series([metrics.get(name) for metrics in records["metrics"]], index=records.index, dtype=object),
                errors="coerce",
            )
            for name in names
        }
    )


def show_mean(column, label: str, values: pd.Series) -> None:
    column.metric(label, "n/a" if values.dropna().empty else f"{values.mean():.4f}")


def read_evidence(evidence_path: str | None, folder: Path = PHASE1_DIR) -> dict:
    """Read an evidence file inside the folder, or return an empty dict."""
    try:
        path = (folder / evidence_path).resolve()
        evidence = json.loads(path.read_text(encoding="utf-8")) if path.is_relative_to(folder.resolve()) else {}
    except (OSError, ValueError, TypeError):
        return {}
    return evidence if isinstance(evidence, dict) else {}


def show_mayura(records: pd.DataFrame) -> None:
    st.markdown("#### Mayura")
    done = metric_columns(
        records[records["status"] == "completed"], "numeric_precision", "numeric_recall", "numeric_f1"
    )
    columns = st.columns(5)
    columns[0].metric("Translations", len(done))
    columns[1].metric("Failed Translations", len(records) - len(done))
    show_mean(columns[2], "Translation Numeric F1", done["numeric_f1"])
    show_mean(columns[3], "Translation Numeric Precision", done["numeric_precision"])
    show_mean(columns[4], "Translation Numeric Recall", done["numeric_recall"])
    st.caption("These scores cover dates, amounts and numbers only. They do not show that the meaning was preserved.")
    if done.empty:
        return
    languages = done.groupby("language", as_index=False).agg(
        translations=("input_id", "size"),
        numeric_f1=("numeric_f1", "mean"),
        numeric_precision=("numeric_precision", "mean"),
        numeric_recall=("numeric_recall", "mean"),
    )
    st.dataframe(languages, width="stretch", hide_index=True)
    st.bar_chart(
        languages, x="language", y="numeric_f1", stack=False, x_label="Target language", y_label="Numeric F1"
    )
    evidence = [read_evidence(path) for path in done["evidence_path"]]
    st.markdown("**Translation examples**")
    st.dataframe(
        done[["input_id", "language", "numeric_f1"]].assign(
            source_text=[item.get("source_text") for item in evidence],
            translated_text=[item.get("translated_text") for item in evidence],
        ),
        width="stretch",
        hide_index=True,
    )


def show_document_ai(records: pd.DataFrame) -> None:
    st.markdown("#### Document AI")
    columns = st.columns(4)
    counts = records["status"].value_counts()
    columns[0].metric("Documents Processed", len(records))
    columns[1].metric("Completed Jobs", int(counts.get("completed", 0)))
    columns[2].metric("Partially Completed Jobs", int(counts.get("partially_completed", 0)))
    columns[3].metric("Failed Jobs", int(counts.drop(["completed", "partially_completed"], errors="ignore").sum()))

    fields = pd.DataFrame(
        [
            {"input_id": input_id, **field, "confidence": (metrics.get("confidence") or {}).get(field["field"])}
            for input_id, metrics in zip(records["input_id"], records["metrics"])
            for field in metrics.get("fields") or []
        ]
    )
    if not fields.empty:
        fields["confidence"] = [None if value is None else str(value) for value in fields["confidence"]]
        columns = st.columns(3)
        show_mean(columns[0], "Extraction F1", metric_columns(records, "extraction_f1")["extraction_f1"])
        show_mean(columns[1], "Date Accuracy", fields.loc[fields["type"] == "date", "exact_match"].astype(float))
        is_amount = fields["type"].isin(["amount", "currency"])
        show_mean(columns[2], "Amount Accuracy", fields.loc[is_amount, "exact_match"].astype(float))
        st.caption(
            "Jobs without output are not in these scores. Confidence is reported by the API; it is not accuracy."
        )
        st.dataframe(fields, width="stretch", hide_index=True)
    st.dataframe(
        records[["input_id", "capability", "language", "evaluation_type", "status"]], width="stretch", hide_index=True
    )


def show_prism(records: pd.DataFrame) -> None:
    st.markdown("#### Prism")
    decisions = metric_columns(records, "acceptable_probability").assign(
        **{
            name: [metrics.get(name) for metrics in records["metrics"]]
            for name in ("question_id", "question_type", "prism_route", "route")
        },
        failed_checks=[", ".join(metrics.get("failed_checks") or []) for metrics in records["metrics"]],
    )
    is_done = decisions["status"] == "completed"
    columns = st.columns(5)
    columns[0].metric("Total Decisions", int(is_done.sum()))
    columns[1].metric("Failed Decisions", int((~is_done).sum()))
    columns[2].metric("Auto-pass", int((decisions["route"] == "auto_pass").sum()))
    columns[3].metric("Human Review", int((decisions["route"] == "human_review").sum()))
    columns[4].metric("Fail", int((decisions["route"] == "fail").sum()))
    st.caption(
        "Prism is a second opinion and does not change the deterministic scores. Its probabilities are not "
        "guaranteed chances of being right, and the routing thresholds need checking against labelled examples. "
        "A failed deterministic check blocks auto-pass, and a failed decision goes to human review."
    )
    st.markdown("**Decision distribution**")
    routes = decisions.groupby(["question_id", "route"], as_index=False).size()
    st.bar_chart(
        routes, x="question_id", y="size", color="route", stack=False, x_label="Question", y_label="Decisions"
    )

    probabilities = []
    for input_id, metrics in zip(records["input_id"], records["metrics"]):
        answer = metrics.get("answer") or {}
        options = {"yes": answer["noul"]} if "noul" in answer else answer.get("probabilities") or {}
        probabilities += [
            {"input_id": input_id, "question_id": metrics.get("question_id"), "option": option, "probability": value}
            for option, value in options.items()
        ]
    if probabilities:
        probabilities = pd.DataFrame(probabilities)
        means = probabilities.groupby(["question_id", "option"], as_index=False)["probability"].mean()
        st.markdown("**Probability distribution** (as returned; yes/no questions return only the probability of yes)")
        st.bar_chart(
            means, x="question_id", y="probability", color="option", stack=False,
            x_label="Question", y_label="Mean probability",
        )
        st.dataframe(probabilities, width="stretch", hide_index=True)
    shown = [
        "input_id", "question_id", "question_type", "acceptable_probability", "prism_route", "route", "failed_checks",
        "status",
    ]
    st.dataframe(decisions[shown], width="stretch", hide_index=True)


def text_columns(records: pd.DataFrame, *names: str) -> pd.DataFrame:
    """Add text metrics as columns; an absent value stays empty."""
    values = {name: [metrics.get(name) for metrics in records["metrics"]] for name in names}
    return records.assign(**{name: [None if v is None else str(v) for v in column] for name, column in values.items()})


def show_token_factory(records: pd.DataFrame) -> None:
    st.markdown("#### Token Factory")
    runs = metric_columns(text_columns(records, "model", "finish_reason", "error_kind"), "latency_ms", "numeric_f1")
    runs["total_tokens"] = [(metrics.get("usage") or {}).get("total_tokens") for metrics in runs["metrics"]]
    done = runs[runs["status"] == "completed"]
    columns = st.columns(4)
    columns[0].metric("Completions", len(done))
    columns[1].metric("Failed Completions", len(runs) - len(done))
    columns[2].metric("Models Compared", done["model"].nunique())
    show_mean(columns[3], "Completion Numeric F1", done["numeric_f1"])
    st.caption(
        "Numeric F1 checks only whether the answer kept the dates, amounts and numbers of the reference. "
        "A few prompts cannot rank the models, and latency also depends on answer length and reasoning."
    )
    if not done.empty:
        means = done.groupby("model", as_index=False)[["latency_ms", "numeric_f1"]].mean()
        latency, score = st.columns(2)
        with latency:
            st.bar_chart(means, x="model", y="latency_ms", stack=False, x_label="Model", y_label="Mean latency (ms)")
        with score:
            st.bar_chart(means, x="model", y="numeric_f1", stack=False, x_label="Model", y_label="Mean numeric F1")
    st.dataframe(
        runs[
            ["input_id", "language", "model", "status", "latency_ms", "numeric_f1", "total_tokens", "finish_reason",
             "error_kind"]
        ].assign(answer=[read_evidence(path, PHASE2_DIR).get("text") for path in runs["evidence_path"]]),
        width="stretch",
        hide_index=True,
    )


def show_dictate(records: pd.DataFrame) -> None:
    st.markdown("#### Dictate")
    scores = ["wer", "cer", "numeric_f1", "text_wer", "text_cer", "text_numeric_f1"]
    runs = metric_columns(text_columns(records, "model", "degraded", "error_kind"), "latency_ms", *scores)
    done = runs[runs["status"] == "completed"]
    columns = st.columns(5)
    columns[0].metric("Dictations", len(done))
    columns[1].metric("Failed Dictations", len(runs) - len(done))
    show_mean(columns[2], "Dictate WER", done["wer"])
    show_mean(columns[3], "Dictate CER", done["cer"])
    show_mean(columns[4], "Dictate Numeric F1", done["numeric_f1"])
    st.caption(
        "WER and CER: lower is better. The cards score the raw transcript; the text_ columns score the finished text. "
        "These are text comparisons and do not measure audio quality."
    )
    evidence = [read_evidence(path, PHASE2_DIR) for path in runs["evidence_path"]]
    st.dataframe(
        runs[["input_id", "language", "model", "status", "latency_ms", *scores, "degraded", "error_kind"]].assign(
            **{name: [item.get(name) for item in evidence] for name in ("reference", "transcript", "text")}
        ),
        width="stretch",
        hide_index=True,
    )


def show_voice_agents(records: pd.DataFrame) -> None:
    st.markdown("#### Voice Agents")
    scores = ["numeric_precision", "numeric_recall", "numeric_f1"]
    runs = metric_columns(text_columns(records, "interaction_id", "error_kind", "not_scored"), "latency_ms", *scores)
    done = runs[runs["status"] == "completed"]
    exact = pd.Series([metrics.get("numeric_exact_match") for metrics in done["metrics"]], dtype=object).dropna()
    columns = st.columns(4)
    columns[0].metric("Voice Sessions", len(runs))
    columns[1].metric("Completed Sessions", len(done))
    columns[2].metric("Failed Sessions", len(runs) - len(done))
    latency = done["latency_ms"].mean()
    columns[3].metric("Mean Reply Latency", "n/a" if pd.isna(latency) else f"{latency:.0f} ms")
    columns = st.columns(4)
    show_mean(columns[0], "Voice Numeric Precision", done["numeric_precision"])
    show_mean(columns[1], "Voice Numeric Recall", done["numeric_recall"])
    show_mean(columns[2], "Voice Numeric F1", done["numeric_f1"])
    columns[3].metric("Voice Exact-Match Rate", "n/a" if exact.empty else f"{exact.astype(bool).mean():.1%}")
    st.caption(
        "A completed session only means that the agent replied. The numeric scores show separately whether the reply "
        "kept the dates, amounts and numbers of the recording. Failed and unscored sessions are not in the scores. "
        "A few synthetic recordings cannot show how good an agent is in real conversations."
    )
    evidence = [read_evidence(path, PHASE3_DIR) for path in runs["evidence_path"]]
    entities = {
        name: [None if metrics.get(name) is None else format_entities(metrics[name]) for metrics in runs["metrics"]]
        for name in ("expected_entities", "preserved_entities", "missing_entities", "unexpected_entities")
    }
    shown = runs[["interaction_id", "language", "status", "latency_ms", *scores, "not_scored", "error_kind"]]
    st.dataframe(
        shown.assign(
            user_transcript=[item.get("user_transcript") for item in evidence],
            agent_transcript=[item.get("agent_transcript") for item in evidence],
            **entities,
        ),
        width="stretch",
        hide_index=True,
    )


def show_other_products(records: pd.DataFrame) -> None:
    st.markdown("#### Other products")
    st.dataframe(
        metric_columns(records, "wer", "cer", "numeric_f1").drop(columns=["metrics", "evidence_path"]),
        width="stretch",
        hide_index=True,
    )


def show_phase1() -> None:
    st.subheader("Phase 1 Integrations")
    records = load_integrations(PHASE1_DIR, "Phase 1")
    if records.empty:
        st.info(
            "No Phase 1 evaluation records yet. Save them to outputs/phase1_integrations/ with "
            "app.phase1_workflow.save_run. The other sections are not affected."
        )
        return
    show_one_mode(records, {"mayura": show_mayura, "document_ai": show_document_ai, "prism": show_prism}, "phase1_mode")


def show_phase2() -> None:
    st.subheader("Phase 2 Integrations")
    records = load_integrations(PHASE2_DIR, "Phase 2")
    if records.empty:
        st.caption(
            "No Phase 2 evaluation records yet. A live run of backend/scripts/smoke_phase2_live.py saves them to "
            "outputs/phase2_integrations/."
        )
        return
    show_one_mode(records, {"token_factory": show_token_factory, "dictate": show_dictate}, "phase2_mode")


def show_phase3() -> None:
    st.subheader("Phase 3 Integrations")
    records = load_integrations(PHASE3_DIR, "Phase 3")
    if records.empty:
        st.caption(
            "No Phase 3 evaluation records yet. A live run of backend/scripts/smoke_phase3_live.py saves them to "
            "outputs/phase3_integrations/."
        )
        return
    show_one_mode(records, {"voice_agents": show_voice_agents}, "phase3_mode")


def show_one_mode(records: pd.DataFrame, sections: dict, key: str) -> None:
    """Let the user pick one result source and show only its records, product by product."""
    modes = [mode for mode in MODE_LABELS if mode in set(records["mode"])]
    mode = st.radio("Result source", modes, format_func=MODE_LABELS.get, horizontal=True, key=key)
    st.markdown(f"**Source: {MODE_LABELS[mode]}**")
    if mode == "offline_fixture":
        st.caption("Synthetic responses that test the pipeline. These numbers say nothing about Sarvam models.")
    st.caption("Sources are never combined. The sidebar filters do not apply to this section.")
    records = records[records["mode"] == mode]
    keys = records["product"].where(records["product"].isin(sections), "other")
    for key, show in {**sections, "other": show_other_products}.items():
        if (keys == key).any():
            try:
                show(records[keys == key])
            except (AttributeError, KeyError, TypeError, ValueError):
                st.warning(f"Some {key} records have metrics that this section cannot show.")


# Sidebar filters
st.sidebar.header("Filters")
models = sorted(df["model"].dropna().unique().tolist())
selected_models = st.sidebar.multiselect("Models", models, default=models)
langs = sorted(df["language"].dropna().unique().tolist())
selected_langs = st.sidebar.multiselect("Languages", langs, default=langs)
only_executed = st.sidebar.checkbox("Only executed runs (exclude skipped)", value=True)

filtered = df[df["model"].isin(selected_models) & df["language"].isin(selected_langs)].copy()
if only_executed:
    filtered = filtered[filtered["run_status"] != "skipped"]

# 1. Overview KPIs
st.subheader("Overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Rows Shown", len(filtered))
c2.metric("Passed (TTS+STT)", int((filtered["run_status"] == "passed").sum()))
c3.metric("API Failures", int((filtered["run_status"] == "failed").sum()))
c4.metric("Skipped (Unverified)", int((filtered["run_status"] == "skipped").sum()))
stt_ok_df = filtered[filtered["stt_ok"] == True]
lang_match = int((stt_ok_df["detected_language"] == stt_ok_df["language"]).sum())
c5.metric("Language Match", f"{lang_match}/{len(stt_ok_df)}")

# 2. Latency Chart
exec_df = filtered[filtered["tts_ok"] == True].copy()
if not exec_df.empty:
    st.subheader("Latency (ms) — TTS vs. STT")
    tts_col, stt_col = st.columns(2)
    with tts_col:
        model_bar_chart(exec_df, "tts_latency_ms", "TTS latency (ms)")
    with stt_col:
        model_bar_chart(exec_df, "stt_latency_ms", "STT latency (ms)")

    # 3. CER / WER Summary
    st.subheader("Raw, Unnormalized Text Metrics (CER & WER)")
    st.caption(
        "These scores compare raw strings before script transliteration or ITN normalization. "
        "Do not interpret them as semantic accuracy or numeric-preservation scores."
    )
    cer_col, wer_col = st.columns(2)
    with cer_col:
        model_bar_chart(exec_df, "cer", "Raw CER")
    with wer_col:
        model_bar_chart(exec_df, "wer", "Raw WER")

# 4. Numeric Preservation
st.subheader("Numeric Preservation")
st.caption(
    "WER and CER measure textual differences. Numeric Entity F1 measures whether the extracted dates, amounts, "
    "percentages and numbers match. A perfect numeric score does not imply a perfect transcript. "
    "This pilot has only one sample per model and language, so it cannot rank the models."
)
numeric_df = load_numeric(NUMERIC_JSON, read_numeric_json)
numeric_csv_df = load_numeric(NUMERIC_CSV, lambda: pd.read_csv(NUMERIC_CSV, encoding="utf-8-sig"))
if numeric_df is not None and numeric_csv_df is not None:
    if not numeric_df.reset_index(drop=True).equals(numeric_csv_df.reset_index(drop=True)):
        st.warning("evaluation.json and summary.csv hold different results. Regenerate both; evaluation.json is shown.")
elif numeric_df is None:
    numeric_df = numeric_csv_df

if numeric_df is not None:
    numeric_df = numeric_df[numeric_df["model"].isin(selected_models) & numeric_df["language"].isin(selected_langs)]
    if numeric_df.empty:
        st.info("No numeric results match the selected filters.")
    else:
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Numeric Precision", f"{numeric_df['precision'].mean():.4f}")
        n2.metric("Numeric Recall", f"{numeric_df['recall'].mean():.4f}")
        n3.metric("Numeric Entity F1", f"{numeric_df['f1'].mean():.4f}")
        n4.metric("Exact Match Rate", f"{numeric_df['exact_match'].mean():.1%}")

        st.markdown("**Model comparison** (mean over the languages shown)")
        model_summary = numeric_df.groupby("model", as_index=False).agg(
            records=("id", "size"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            exact_matches=("exact_match", "sum"),
            raw_cer=("cer", "mean"),
            raw_wer=("wer", "mean"),
        )
        st.dataframe(model_summary, width="stretch", hide_index=True)

        st.markdown("**Numeric Entity F1 by language and model**")
        model_bar_chart(numeric_df, "f1", "Numeric Entity F1")

        st.markdown("**Raw CER and WER alongside Numeric Entity F1** (CER/WER: lower is better; F1: higher is better)")
        st.dataframe(
            numeric_df[["language", "model", "cer", "wer", "f1"]].sort_values(["language", "model"]),
            width="stretch",
            hide_index=True,
        )

        st.markdown("**Record details**")
        st.dataframe(
            numeric_df[NUMERIC_COLUMNS[:-2]].rename(columns={"hypothesis_entities": "predicted_entities"}),
            width="stretch",
            hide_index=True,
        )

# 5. Phase 1 Integrations
show_phase1()

# 6. Phase 2 Integrations
show_phase2()

# 7. Phase 3 Integrations
show_phase3()

# 8. Audio & Transcript Explorer
st.subheader("Audio & Transcript Explorer")
for _, r in exec_df.iterrows():
    with st.expander(
        f"{r['language']} | {r['model']} | speaker={r['speaker']} | "
        f"raw CER={r['cer']} | raw WER={r['wer']}"
    ):
        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.markdown(f"**Reference:** {r['prompt']}")
            st.markdown(f"**Transcript:** {r['transcript']}")
            st.caption(
                f"Detected language: `{r['detected_language']}` | "
                f"TTS: `{r['tts_latency_ms']} ms` | STT: `{r['stt_latency_ms']} ms`"
            )
        with col_b:
            if r.get("audio_file"):
                wav_path = PILOT_DIR / r["audio_file"]
                if wav_path.exists():
                    st.audio(str(wav_path), format="audio/wav")
                else:
                    st.warning(f"WAV file missing: {wav_path}")

# 9. Raw Run Details Table
st.subheader("Run Details")
st.dataframe(filtered, width="stretch")

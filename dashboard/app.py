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

# 5. Audio & Transcript Explorer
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

# 6. Raw Run Details Table
st.subheader("Run Details")
st.dataframe(filtered, width="stretch")

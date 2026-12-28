"""Run the Phase 1 workflow on synthetic responses, without network access or an API key.

The adapters use the real SDK with an in-memory transport. Every record is labelled
``offline_fixture``: the texts, documents and probabilities below are invented, so the
results show that the pipeline works and say nothing about Sarvam models.

Usage: python backend/scripts/run_phase1_fixtures.py [--output-dir PATH]
"""

import argparse
import json
from pathlib import Path
import sys

import httpx
from sarvamai import SarvamAI

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.adapters.document_ai_adapter import DocumentAIAdapter  # noqa: E402
from app.adapters.mayura_adapter import MayuraAdapter  # noqa: E402
from app.adapters.prism_adapter import QUESTIONS, UNCALIBRATED_POLICY, PrismAdapter  # noqa: E402
from app.adapters.sarvam_stt import SarvamSTTAdapter  # noqa: E402
from app.phase1_workflow import (  # noqa: E402
    evaluate_extraction,
    evaluate_transcription,
    evaluate_translation,
    judge,
    save_run,
    summarize_parse,
)


RUN_NAME = "offline_fixture"
SOURCE = "Pay ₹1,499 to Ravi by 28 December."
# Target language: synthetic translation, expected entity, invented probability that it is acceptable.
TRANSLATIONS = {
    "te-IN": ("డిసెంబర్ 28 లోగా రవి కి ₹1,499 చెల్లించండి.", "రవి", 0.97),
    "ta-IN": ("டிசம்பர் 28 க்குள் ரவி க்கு ₹1,999 செலுத்தவும்.", "ரவி", 0.95),
    "mr-IN": ("28 डिसेंबरपर्यंत रवी ला ₹1,499 द्या.", "रवी", 0.6),
}
TRANSCRIPT = "मीटिंग 28 डिसेंबर को है"
EXPECTED_INVOICE = {
    "invoice_number": "FIX/001",
    "invoice_date": "2026-12-28",
    "seller": "Fixture Traders",
    "total": 1499,
    "po_number": None,
}
INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string", "description": "Invoice number"},
        "invoice_date": {"type": "string", "description": "Invoice date"},
        "seller": {"type": "string", "description": "Seller name"},
        "total": {"type": "string", "description": "Invoice total, in INR"},
        "po_number": {"type": "string", "description": "Purchase order number"},
    },
}
INVOICE_TYPES = {"invoice_date": "date", "seller": "entity", "total": "amount"}
DOCUMENTS = {
    "good.pdf": {
        "invoice_number": "FIX/001", "invoice_date": "28 December 2026", "seller": "FIXTURE TRADERS",
        "total": "₹1,499.00", "po_number": None,
    },
    "wrong-total.pdf": {
        "invoice_number": "FIX/001", "invoice_date": "28/12/2026", "seller": "Fixture Traders",
        "total": "₹14,990", "po_number": None,
    },
}
USAGE = {"pages_total": 1, "pages_processed": 1, "pages_succeeded": 1, "pages_failed": 0}


def answer(question: dict, name: str, acceptable: float) -> dict:
    """Build a contract-shaped Prism answer that gives ``acceptable`` to the acceptable options."""
    if question["type"] == "noul":
        return {"type": "noul", "noul": acceptable if "yes" in QUESTIONS[name].acceptable else round(1 - acceptable, 4)}
    options = list(question["criteria"]) if question["type"] == "choice" else [
        str(level) for level in range(len(question["criteria"]))
    ]
    good = QUESTIONS[name].acceptable
    bad_count = len(options) - len(good)
    probabilities = {
        option: round(acceptable / len(good) if option in good else (1 - acceptable) / bad_count, 6)
        for option in options
    }
    if question["type"] == "choice":
        top = max(probabilities, key=probabilities.get)
        confidence = (probabilities[top] - 1 / len(options)) / (1 - 1 / len(options))
        return {
            "type": "choice", "choice": top, "confidence": round(confidence, 4), "probabilities": probabilities,
        }
    return {
        "type": "score", "score": round(sum(int(level) * p for level, p in probabilities.items()), 4),
        "confidence": 0.5, "probabilities": probabilities, "legend": dict(zip(options, question["criteria"])),
    }


def respond(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/translate":
        body = json.loads(request.content)
        if body["target_language_code"] not in TRANSLATIONS:
            return httpx.Response(429, json={"error": {"message": "fixture", "code": "fixture", "request_id": "fx-429"}})
        text = TRANSLATIONS[body["target_language_code"]][0]
        return httpx.Response(
            200, json={"request_id": "fx-translate", "translated_text": text, "source_language_code": "en-IN"}
        )
    if path == "/speech-to-text":
        return httpx.Response(
            200, json={"request_id": "fx-stt", "transcript": TRANSCRIPT, "language_code": "hi-IN"}
        )
    if path == "/v2/systemone":
        body = json.loads(request.content)
        state = body["state"]
        by_text = {text: probability for text, _, probability in TRANSLATIONS.values()}
        acceptable = by_text.get(state.get("translated_text"), 0.99)
        if "result" in state:
            acceptable = 0.98 if state["result"]["total"] == DOCUMENTS["good.pdf"]["total"] else 0.03
        answers = {name: answer(question, name, acceptable) for name, question in body["questions"].items()}
        return httpx.Response(
            200,
            json={"model": body["model"], "answers": answers, "usage": {"input_tokens": 100, "output_tokens": 0}},
        )
    if path in ("/doc-ai/v1/job/parse", "/doc-ai/v1/job/extract"):
        content = request.read()
        name = next(name for name in (*DOCUMENTS, "broken.pdf", "table.pdf") if name.encode() in content)
        return httpx.Response(201, json={"job_id": name, "status": "pending", "run_id": "fx-run"})
    job_id, action = path.removeprefix("/doc-ai/v1/job/").split("/")
    if action == "status":
        failed = job_id == "broken.pdf"
        body = {
            "job_id": job_id, "status": "failed" if failed else "completed", "usage": USAGE,
            "created_at": "2026-12-28T00:00:00Z", "updated_at": "2026-12-28T00:00:00Z",
        }
        if failed:
            body["error"] = {"code": "FIXTURE_FAILURE", "message": "fixture", "retryable": False}
        return httpx.Response(200, json=body)
    if job_id == "table.pdf":
        blocks = [
            {"block_id": "b2", "text": "<table><tr><td>1</td></tr></table>", "layout_tag": "table", "reading_order": 2},
            {"block_id": "b1", "text": "Fixture", "layout_tag": "section-title", "reading_order": 1},
        ]
        document = {"filename": job_id, "page_count": 1, "pages": [{"page_num": 1, "blocks": blocks}]}
        return httpx.Response(
            200,
            json={
                "job_id": job_id, "type": "digitise", "status": "completed", "usage": USAGE, "documents": [document],
            },
        )
    result = DOCUMENTS[job_id]
    annotations = {
        name: {"confidence": 0.0, "sources": []}
        if value is None
        else {"confidence": 0.9, "sources": [{"page_num": 1, "filename": job_id}]}
        for name, value in result.items()
    }
    return httpx.Response(
        200,
        json={
            "job_id": job_id, "type": "extract", "status": "completed", "usage": USAGE, "result": result,
            "annotations": annotations, "version": 1,
        },
    )


def run(output_dir: Path) -> list:
    client = SarvamAI(
        api_subscription_key="offline-fixture", httpx_client=httpx.Client(transport=httpx.MockTransport(respond))
    )
    mayura = MayuraAdapter(client=client)
    documents = DocumentAIAdapter(client=client)
    prism = PrismAdapter(client=client)

    evaluations = []
    for language in (*TRANSLATIONS, "kn-IN"):
        result = mayura.translate(SOURCE, source_language="en-IN", target_language=language)
        entities = [TRANSLATIONS[language][1]] if language in TRANSLATIONS else None
        evaluations.append(evaluate_translation(f"fixture-{language}", result, expected_entities=entities))
    for name in (*DOCUMENTS, "broken.pdf"):
        job = documents.extract(
            b"synthetic fixture", filename=name, content_type="application/pdf", schema=INVOICE_SCHEMA, language="en-IN"
        )
        evaluations.append(
            evaluate_extraction(
                f"fixture-{name}", job, EXPECTED_INVOICE, schema=INVOICE_SCHEMA, language="en-IN",
                field_types=INVOICE_TYPES,
            )
        )
    transcript = SarvamSTTAdapter(client=client).transcribe(
        b"synthetic fixture", filename="fixture.wav", content_type="audio/wav", language="hi-IN"
    )
    evaluations.append(
        evaluate_transcription("fixture-stt", TRANSCRIPT, transcript, language="hi-IN", mode="offline_fixture")
    )

    questions = {
        "mayura": ("intent_preserved", "amount_preserved", "main_problem", "severity"),
        "document_ai": ("invoice_total_agrees", "needs_human_review"),
        "saaras": ("date_preserved",),
    }
    decisions = [
        decision
        for evaluation in evaluations
        if evaluation.record.status == "completed"
        for decision in judge(
            prism, evaluation, {name: QUESTIONS[name] for name in questions[evaluation.record.product]},
            UNCALIBRATED_POLICY,
        )
    ]
    parsed = documents.parse(b"synthetic fixture", filename="table.pdf", content_type="application/pdf")
    evaluations.append(summarize_parse("fixture-table.pdf", parsed))
    return save_run(output_dir, RUN_NAME, evaluations + decisions, overwrite=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "phase1_integrations")
    output_dir = parser.parse_args().output_dir
    records = run(output_dir)
    print(f"Saved {len(records)} OFFLINE FIXTURE records to {output_dir / f'{RUN_NAME}.json'} (0 API calls)")


if __name__ == "__main__":
    main()

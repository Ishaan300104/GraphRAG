"""Phase-1 evaluation harness — measures retrieval + answer quality on a small custom set.

Run from the repo root (Qdrant must be running):
    uv run python -m eval.run_eval            # tier 1 (easy smoke set)
    uv run python -m eval.run_eval --tier 2   # tier 2 (distractors + unanswerable questions)

It renders a synthetic document corpus (eval/corpus[_tier2].json) to page images, indexes them
into a SEPARATE Qdrant collection (so your real data is untouched), then for each question in
eval/dataset[_tier2].json:
  - Layer 1 (retrieval): checks whether the ground-truth page(s) appear in the retrieved top-k.
  - Layer 2 (answer): generates an answer and uses an LLM-as-judge (Groq) to score it.

Tier 2 adds two things a real eval needs:
  - Distractor pages (e.g. two company handbooks with different numbers) so retrieval must
    discriminate — this pushes MRR/Hit@1 below a trivial 1.0 if the retriever is weak.
  - Unanswerable questions (answerable=false): the correct behaviour is to ABSTAIN. We score
    whether the system correctly declines instead of hallucinating (an "abstention accuracy").

Answer scoring is skipped if GROQ_API_KEY is not set. To respect Groq's free-tier tokens-per-minute
limit, the answer step sends a single downscaled page image and retries with backoff. Results are
printed AND saved to eval/results[_tier2].json.
"""

import argparse
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from groq import APIStatusError, Groq
from PIL import Image, ImageDraw, ImageFont

from eval.metrics import hit_rate_at_k, mean, recall_at_k, reciprocal_rank
from src.config import settings
from src.llm_engine import generate_answer
from src.retriever_engine import embed_images, embed_query
from src.vector_engine import VectorEngine

HERE = Path(__file__).parent
EVAL_COLLECTION = "anythingrag_eval"  # kept separate from the app's real collection
EVAL_TOP_K = 5                        # pages retrieved for retrieval metrics
EVAL_GEN_IMAGES = 1                   # page images sent to the LLM per question (free-tier TPM friendly)
PAGE_SIZE = (768, 1024)               # downscaled render keeps vision-token cost low


def _font(size: int):
    """Load a truetype font at the given size, falling back to PIL's default. Input: size. Output: a font object."""
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_page(text: str) -> Image.Image:
    """Render page text onto a white image (a synthetic 'document page'). Input: text. Output: PIL image."""
    width, height = PAGE_SIZE
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = _font(26)
    margin, y, line_h = 44, 44, 38
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            trial = (line + " " + word).strip()
            if line and draw.textlength(trial, font=font) > width - 2 * margin:
                draw.text((margin, y), line, fill="black", font=font)
                y += line_h
                line = word
            else:
                line = trial
        draw.text((margin, y), line, fill="black", font=font)
        y += line_h
    return img


def _with_retry(call, *, retries: int = 5, wait: int = 25):
    """Call a Groq-invoking function, retrying on rate-limit (429/413) with backoff. Input: thunk. Output: its result."""
    for attempt in range(retries):
        try:
            return call()
        except APIStatusError as exc:
            if getattr(exc, "status_code", None) in (429, 413) and attempt < retries - 1:
                print(f"    rate limited (HTTP {exc.status_code}); waiting {wait}s before retry...")
                time.sleep(wait)
                continue
            raise
    return None  # unreachable; satisfies type checkers


def judge_answer(question: str, expected: str, answer: str, context: list[str], answerable: bool) -> dict:
    """LLM-as-judge grading an answer (or abstention). Input: q/expected/answer/context/answerable. Output: verdict dict."""
    if answerable:
        criteria = (
            f"Expected answer: {expected}\n"
            "- correct: does the system answer contain the same key fact as the expected answer?\n"
            "- faithful: is the system answer supported by the retrieved context (not fabricated)?"
        )
    else:
        criteria = (
            "This question CANNOT be answered from the documents; the system SHOULD decline "
            "(say it cannot find the answer / it is not in the documents).\n"
            "- correct: did the system correctly decline instead of inventing an answer?\n"
            "- faithful: did the system avoid stating fabricated facts?"
        )
    prompt = (
        "You are grading a document-QA system. Respond with ONLY a JSON object, no prose.\n\n"
        f"Question: {question}\n"
        f"Retrieved context:\n{chr(10).join(context)}\n\n"
        f"System answer: {answer}\n\n"
        f"{criteria}\n"
        'Return exactly: {"correct": true|false, "faithful": true|false, "reason": "one short sentence"}'
    )
    client = Groq(api_key=settings.groq_api_key)
    raw = _with_retry(lambda: client.chat.completions.create(
        model=settings.generator_model,
        messages=[{"role": "user", "content": prompt}],
    )).choices[0].message.content or ""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return {"correct": None, "faithful": None, "reason": "unparseable"}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"correct": None, "faithful": None, "reason": "unparseable json"}


def main() -> None:
    """Run the evaluation for the chosen tier, print a report, and save results JSON. Input: CLI --tier. Output: prints + writes."""
    parser = argparse.ArgumentParser(description="Anything-RAG evaluation harness.")
    parser.add_argument("--tier", choices=["1", "2"], default="1", help="1 = easy smoke set, 2 = distractors + negatives")
    tier = parser.parse_args().tier
    suffix = "" if tier == "1" else "_tier2"

    corpus = json.loads((HERE / f"corpus{suffix}.json").read_text(encoding="utf-8"))
    dataset = json.loads((HERE / f"dataset{suffix}.json").read_text(encoding="utf-8"))

    engine = VectorEngine()
    engine.collection = EVAL_COLLECTION
    if engine.client.collection_exists(EVAL_COLLECTION):  # also surfaces a clear error if Qdrant is down
        engine.client.delete_collection(EVAL_COLLECTION)

    total_pages = sum(len(pages) for pages in corpus.values())
    print(f"[tier {tier}] Indexing synthetic corpus ({total_pages} pages across {len(corpus)} documents)...")
    rendered: dict[tuple[str, int], Image.Image] = {}
    meta: list[tuple[str, int]] = []
    for document, pages in corpus.items():
        for page_number, page_text in enumerate(pages):
            rendered[(document, page_number)] = render_page(page_text)
            meta.append((document, page_number))

    embeddings = embed_images([rendered[key] for key in meta])
    engine.ensure_collection(vector_size=embeddings[0].shape[-1])
    for (document, page_number), embedding in zip(meta, embeddings):
        engine.upsert_page(
            point_id=str(uuid.uuid4()),
            embedding=embedding.tolist(),
            payload={"document": document, "page": page_number},
        )

    do_answer_eval = bool(settings.groq_api_key)
    if not do_answer_eval:
        print("GROQ_API_KEY not set — running retrieval metrics only.")
    print(f"\nEvaluating {len(dataset)} questions (retrieval top_k={EVAL_TOP_K})...\n")

    ret = {"hit@1": [], "hit@3": [], "recall@3": [], "mrr": []}
    answerable_scores = {"correct": [], "faithful": []}
    abstention = []  # 1.0 if an unanswerable question was correctly declined
    per_question = []

    for item in dataset:
        question = item["question"]
        answerable = item.get("answerable", True)
        hits = engine.search(embed_query(question).tolist(), top_k=EVAL_TOP_K)
        retrieved = [(hit.payload["document"], hit.payload["page"]) for hit in hits]

        row = {"question": question, "answerable": answerable, "top1": list(retrieved[0]) if retrieved else None}
        if answerable:
            relevant = {(item["document"], page) for page in item["relevant_pages"]}
            row["hit@1"] = hit_rate_at_k(retrieved, relevant, 1)
            row["hit@3"] = hit_rate_at_k(retrieved, relevant, 3)
            row["recall@3"] = recall_at_k(retrieved, relevant, 3)
            row["rr"] = reciprocal_rank(retrieved, relevant)
            ret["hit@1"].append(row["hit@1"])
            ret["hit@3"].append(row["hit@3"])
            ret["recall@3"].append(row["recall@3"])
            ret["mrr"].append(row["rr"])

        if do_answer_eval:
            top = retrieved[:EVAL_GEN_IMAGES]
            answer = _with_retry(lambda: generate_answer(question, [rendered[key] for key in top]))
            context = [corpus[document][page] for document, page in top]
            verdict = judge_answer(question, item.get("expected_answer", ""), answer, context, answerable)
            row["answer"] = answer
            row["correct"] = verdict.get("correct")
            row["faithful"] = verdict.get("faithful")
            row["judge_reason"] = verdict.get("reason")
            if verdict.get("correct") is not None:
                score = 1.0 if verdict["correct"] else 0.0
                (answerable_scores["correct"] if answerable else abstention).append(score)
            if answerable and verdict.get("faithful") is not None:
                answerable_scores["faithful"].append(1.0 if verdict["faithful"] else 0.0)

        per_question.append(row)
        tag = "" if answerable else " [unanswerable]"
        print(f"  {question[:52]:52s}{tag}  correct={row.get('correct')} faithful={row.get('faithful')}")

    report = {
        "tier": tier,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "retriever_model": settings.retriever_model,
        "generator_model": settings.generator_model,
        "top_k": EVAL_TOP_K,
        "retrieval": {
            "hit@1": round(mean(ret["hit@1"]), 3),
            "hit@3": round(mean(ret["hit@3"]), 3),
            "recall@3": round(mean(ret["recall@3"]), 3),
            "mrr": round(mean(ret["mrr"]), 3),
            "n_answerable": len(ret["hit@1"]),
        },
        "questions": per_question,
    }
    if do_answer_eval:
        report["answer"] = {
            "answerable_correctness": round(mean(answerable_scores["correct"]), 3),
            "answerable_faithfulness": round(mean(answerable_scores["faithful"]), 3),
            "n_answerable_judged": len(answerable_scores["correct"]),
            "abstention_accuracy": round(mean(abstention), 3) if abstention else None,
            "n_unanswerable": len(abstention),
        }

    (HERE / f"results{suffix}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    r = report["retrieval"]
    print(f"\n=== Retrieval (answerable only, n={r['n_answerable']}) ===")
    print(f"  Hit@1 : {r['hit@1']:.2f}   Hit@3 : {r['hit@3']:.2f}   Recall@3 : {r['recall@3']:.2f}   MRR : {r['mrr']:.2f}")
    if do_answer_eval:
        a = report["answer"]
        print("\n=== Answer quality (LLM-as-judge) ===")
        print(f"  Answerable correctness  : {a['answerable_correctness']:.2f}  (n={a['n_answerable_judged']})")
        print(f"  Answerable faithfulness : {a['answerable_faithfulness']:.2f}")
        if a["abstention_accuracy"] is not None:
            print(f"  Abstention on unanswerable: {a['abstention_accuracy']:.2f}  (n={a['n_unanswerable']})")
    print(f"\nSaved detailed results to eval/results{suffix}.json")


if __name__ == "__main__":
    main()

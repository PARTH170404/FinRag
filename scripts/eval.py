"""
scripts/eval.py — Evaluate retrieval quality (Hit Rate, MRR, Precision@K).

Usage:
    python scripts/eval.py --qa-file tests/sample_qa.json

The QA file should be a list of dicts:
[
  {
    "question": "What was Tesla's Q3 2023 revenue?",
    "expected_source": "tesla_10k_2023.pdf",
    "expected_answer_keywords": ["revenue", "23.35 billion"]
  },
  ...
]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.vector_store import vector_store
from app.core.reranker import reranker
from conf.config import rag_cfg


def hit_rate(ranked: list[dict], expected_source: str) -> bool:
    """Did the expected document appear in the results?"""
    return any(h["source"] == expected_source for h in ranked)


def reciprocal_rank(ranked: list[dict], expected_source: str) -> float:
    """Reciprocal rank of the first hit from the expected source."""
    for i, h in enumerate(ranked, 1):
        if h["source"] == expected_source:
            return 1.0 / i
    return 0.0


def evaluate(qa_pairs: list[dict]) -> dict:
    hit_rates, rr_scores = [], []

    for i, qa in enumerate(qa_pairs, 1):
        question  = qa["question"]
        expected  = qa.get("expected_source", "")
        print(f"[{i}/{len(qa_pairs)}] Q: {question[:60]}...")

        # Retrieve
        hits   = vector_store.search(question, top_k=rag_cfg.TOP_K_RETRIEVE)
        ranked = reranker.rerank(question, hits, top_n=rag_cfg.TOP_N_RERANK)

        hr = hit_rate(ranked, expected)
        rr = reciprocal_rank(ranked, expected)

        hit_rates.append(hr)
        rr_scores.append(rr)

        status = "✅" if hr else "❌"
        print(f"   {status} Hit: {hr} | RR: {rr:.3f}")

    n = len(qa_pairs)
    results = {
        "num_questions":  n,
        "hit_rate":       round(sum(hit_rates) / n, 4),
        "mrr":            round(sum(rr_scores) / n, 4),
        "hits":           int(sum(hit_rates)),
        "misses":         n - int(sum(hit_rates)),
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="FinRAG retrieval evaluator")
    parser.add_argument("--qa-file", type=str, required=True, help="Path to QA JSON file")
    args = parser.parse_args()

    qa_path = Path(args.qa_file)
    if not qa_path.exists():
        print(f"❌ QA file not found: {qa_path}")
        sys.exit(1)

    with qa_path.open() as f:
        qa_pairs = json.load(f)

    print(f"\n🔍 Evaluating {len(qa_pairs)} questions...\n")
    results = evaluate(qa_pairs)

    print("\n" + "=" * 40)
    print("📊 EVALUATION RESULTS")
    print("=" * 40)
    print(f"  Questions:  {results['num_questions']}")
    print(f"  Hit Rate:   {results['hit_rate']:.1%}   ({results['hits']} hits, {results['misses']} misses)")
    print(f"  MRR:        {results['mrr']:.4f}")
    print("=" * 40)

    # Save results
    out_path = Path("eval_results.json")
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Results saved to {out_path}")


if __name__ == "__main__":
    main()

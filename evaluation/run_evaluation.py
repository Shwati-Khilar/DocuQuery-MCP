
"""
run_evaluation.py - Retrieval evaluation for DocuQuery MCP.

Calculates Hit@1, Hit@3, Hit@5 and MRR using manually
verified document and page references from benchmark.json.
"""

import json
import sys
import logging
from pathlib import Path

# Allow imports from src/
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from vector_store import VectorStore

BENCHMARK_PATH = ROOT_DIR / "evaluation" / "benchmark.json"
DATA_DIR = ROOT_DIR / "data" / "chroma_db"
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"

TOP_K = 5


def load_benchmark():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def is_relevant(hit, question):
    """
    Page-level relevance:
    a retrieved chunk is relevant when its document and page
    match the manually verified ground-truth document and page.
    """
    return (
        hit["doc_name"] == question["expected_source"]
        and hit["page_number"] == question["expected_page"]
    )


def evaluate_question(vector_store, question):
    hits = vector_store.query(question["question"], top_k=TOP_K)

    relevant_rank = None

    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit, question):
            relevant_rank = rank
            break

    return {
        "id": question["id"],
        "question": question["question"],
        "expected_source": question["expected_source"],
        "expected_page": question["expected_page"],
        "retrieved": [
            {
                "rank": rank,
                "document": hit["doc_name"],
                "page": hit["page_number"],
                "distance": hit["distance"],
                "relevant": is_relevant(hit, question),
            }
            for rank, hit in enumerate(hits, start=1)
        ],
        "first_relevant_rank": relevant_rank,
        "reciprocal_rank": 1 / relevant_rank if relevant_rank else 0,
    }


def calculate_metrics(results):
    total = len(results)

    metrics = {}

    for k in (1, 3, 5):
        hits = sum(
            1 for result in results
            if result["first_relevant_rank"] is not None
            and result["first_relevant_rank"] <= k
        )
        metrics[f"Hit@{k}"] = round(hits / total, 4)

    metrics["MRR"] = round(
        sum(result["reciprocal_rank"] for result in results) / total,
        4,
    )

    metrics["total_answerable_questions"] = total
    metrics["successful_retrievals_at_5"] = sum(
        1 for result in results
        if result["first_relevant_rank"] is not None
        and result["first_relevant_rank"] <= 5
    )

    return metrics


def main():
    logging.basicConfig(level=logging.WARNING)

    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(f"Benchmark not found: {BENCHMARK_PATH}")

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            "Vector database not found. Run scripts/ingest.py first."
        )

    benchmark = load_benchmark()

    answerable_questions = [
        question for question in benchmark["questions"]
        if question["answerable"]
    ]

    print("DocuQuery MCP - Retrieval Evaluation")
    print("=" * 45)
    print(f"Total benchmark questions: {len(benchmark['questions'])}")
    print(f"Answerable questions: {len(answerable_questions)}")
    print(f"Unanswerable questions excluded: "
          f"{len(benchmark['questions']) - len(answerable_questions)}")
    print("\nLoading vector store...")

    vector_store = VectorStore(persist_directory=str(DATA_DIR))

    results = []

    for index, question in enumerate(answerable_questions, start=1):
        result = evaluate_question(vector_store, question)
        results.append(result)

        rank = result["first_relevant_rank"]
        status = f"Rank {rank}" if rank else "MISS"

        print(f"[{index:02}/{len(answerable_questions)}] "
              f"{question['id']} - {status}")

    metrics = calculate_metrics(results)

    print("\nRetrieval Metrics")
    print("-" * 45)

    for name, value in metrics.items():
        if name.startswith("Hit@") or name == "MRR":
            print(f"{name}: {value:.2%}" if name.startswith("Hit@")
                  else f"{name}: {value:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "benchmark": benchmark["benchmark_name"],
        "evaluation_type": "page-level retrieval",
        "metrics": metrics,
        "results": results,
    }

    output_path = RESULTS_DIR / "retrieval_metrics.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()

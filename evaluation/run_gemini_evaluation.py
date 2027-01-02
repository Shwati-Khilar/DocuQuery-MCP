import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]

# Load the API key from the local .env file.
load_dotenv(ROOT_DIR / ".env")

# Import the existing project modules.
sys.path.insert(0, str(ROOT_DIR / "src"))

from vector_store import VectorStore
from qa_tool import QATool


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Gemini answer generation using the DocuQuery benchmark."
    )
    parser.add_argument(
        "--answerable-only",
        action="store_true",
        help="Evaluate only questions with known answers."
    )
    parser.add_argument(
        "--unanswerable-only",
        action="store_true",
        help="Evaluate only intentionally unanswerable questions."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of questions evaluated."
    )
    args = parser.parse_args()

    benchmark_path = ROOT_DIR / "evaluation" / "benchmark.json"
    results_dir = ROOT_DIR / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(benchmark_path, "r", encoding="utf-8") as file:
        benchmark = json.load(file)

    questions = benchmark["questions"]

    if args.answerable_only and args.unanswerable_only:
        raise ValueError(
            "Choose either --answerable-only or --unanswerable-only."
        )

    if args.answerable_only:
        questions = [q for q in questions if q["answerable"]]
    elif args.unanswerable_only:
        questions = [q for q in questions if not q["answerable"]]

    if args.limit is not None:
        questions = questions[:args.limit]

    index_path = (
        ROOT_DIR / "data" / "evaluation_indexes" / "chunk_900_150"
    )

    if not index_path.exists():
        raise FileNotFoundError(
            f"Evaluation index not found: {index_path}"
        )

    vector_store = VectorStore(persist_directory=str(index_path))
    qa_tool = QATool(vector_store)

    results = []

    print(f"\nEvaluating {len(questions)} questions...")
    print("Using chunk configuration: 900/150\n")

    for index, question in enumerate(questions, start=1):
        print(
            f"[{index}/{len(questions)}] "
            f"{question['id']}: {question['question']}"
        )

        start_time = time.perf_counter()

        try:
            answer = qa_tool.answer(
                question["question"],
                top_k=5
            )

            latency_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2
            )

            result = {
                "id": question["id"],
                "question": question["question"],
                "answerable": question["answerable"],
                "expected_answer": question.get("expected_answer"),
                "expected_source": question.get("expected_source"),
                "expected_page": question.get("expected_page"),
                "relevant_evidence": question.get("relevant_evidence"),
                "generated_answer": answer,
                "generation_latency_ms": latency_ms,
                "status": "success",
                "error": None
            }

            print(f"Completed in {latency_ms} ms\n")

        except Exception as error:
            result = {
                "id": question["id"],
                "question": question["question"],
                "answerable": question["answerable"],
                "expected_answer": question.get("expected_answer"),
                "expected_source": question.get("expected_source"),
                "expected_page": question.get("expected_page"),
                "relevant_evidence": question.get("relevant_evidence"),
                "generated_answer": None,
                "generation_latency_ms": None,
                "status": "error",
                "error": str(error)
            }

            print(f"ERROR: {error}\n")

        results.append(result)

    successful = sum(
        1 for result in results if result["status"] == "success"
    )

    output = {
        "evaluation_name": "DocuQuery Gemini Answer Evaluation",
        "benchmark": benchmark["benchmark_name"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "chunk_size": 900,
        "chunk_overlap": 150,
        "top_k": 5,
        "total_questions": len(results),
        "successful": successful,
        "failed": len(results) - successful,
        "results": results
    }

    output_path = results_dir / "gemini_answer_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("=" * 55)
    print("GEMINI EVALUATION SUMMARY")
    print("=" * 55)
    print(f"Total questions : {len(results)}")
    print(f"Successful      : {successful}")
    print(f"Failed          : {len(results) - successful}")
    print(f"Results saved   : {output_path}")


if __name__ == "__main__":
    main()
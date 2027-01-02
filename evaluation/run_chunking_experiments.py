
"""
Controlled chunking experiments for DocuQuery MCP.

Compares retrieval quality and performance across chunk sizes
using isolated ChromaDB indexes. Does not modify the main index.
"""

import json
import logging
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from ingestion import DocumentIngester
from vector_store import VectorStore

PDFS_DIR = ROOT_DIR / "pdfs"
BENCHMARK_PATH = ROOT_DIR / "evaluation" / "benchmark.json"
INDEX_ROOT = ROOT_DIR / "data" / "evaluation_indexes"
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"

TOP_K = 5

CONFIGURATIONS = [
    {"chunk_size": 300, "chunk_overlap": 50},
    {"chunk_size": 600, "chunk_overlap": 100},
    {"chunk_size": 900, "chunk_overlap": 150},
    {"chunk_size": 600, "chunk_overlap": 50},
]


def load_benchmark():
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as file:
        benchmark = json.load(file)

    return [
        q for q in benchmark["questions"]
        if q["answerable"]
    ]


def is_relevant(hit, question):
    return (
        hit["doc_name"] == question["expected_source"]
        and hit["page_number"] == question["expected_page"]
    )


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
        sum(r["reciprocal_rank"] for r in results) / total,
        4,
    )

    return metrics


def evaluate_question(vector_store, question):
    start = time.perf_counter()
    hits = vector_store.query(question["question"], top_k=TOP_K)
    elapsed_ms = (time.perf_counter() - start) * 1000

    relevant_rank = None

    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit, question):
            relevant_rank = rank
            break

    return {
        "id": question["id"],
        "first_relevant_rank": relevant_rank,
        "reciprocal_rank": (
            1 / relevant_rank if relevant_rank else 0
        ),
        "retrieval_latency_ms": round(elapsed_ms, 3),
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
    }


def run_experiment(config, questions):
    size = config["chunk_size"]
    overlap = config["chunk_overlap"]

    index_dir = INDEX_ROOT / f"chunk_{size}_{overlap}"

    print("\n" + "=" * 55)
    print(f"Experiment: chunk_size={size}, overlap={overlap}")
    print("=" * 55)

    # Only remove this experiment's dedicated index.
    if index_dir.exists():
        shutil.rmtree(index_dir)

    # Step 1: Parse PDFs and create chunks.
    ingester = DocumentIngester(
        pdfs_dir=PDFS_DIR,
        chunk_size=size,
        chunk_overlap=overlap,
    )

    start = time.perf_counter()
    chunks = ingester.ingest_all()
    ingestion_seconds = time.perf_counter() - start

    if not chunks:
        raise RuntimeError("No chunks were generated.")

    # Step 2: Build a fresh, isolated vector index.
    index_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()

    vector_store = VectorStore(
        persist_directory=str(index_dir)
    )

    vector_store.add_documents(chunks)

    indexing_seconds = time.perf_counter() - start

    # Warm up retrieval once; exclude it from measurements.
    vector_store.query(questions[0]["question"], top_k=TOP_K)

    # Step 3: Evaluate all answerable benchmark questions.
    results = []

    for question in questions:
        results.append(
            evaluate_question(vector_store, question)
        )

    metrics = calculate_metrics(results)

    latencies = [
        result["retrieval_latency_ms"]
        for result in results
    ]

    metrics["average_retrieval_latency_ms"] = round(
        statistics.mean(latencies), 3
    )
    metrics["median_retrieval_latency_ms"] = round(
        statistics.median(latencies), 3
    )

    output = {
        "configuration": config,
        "chunk_count": len(chunks),
        "ingestion_seconds": round(ingestion_seconds, 3),
        "indexing_seconds": round(indexing_seconds, 3),
        "metrics": metrics,
        "results": results,
    }

    print(f"Chunks generated: {len(chunks)}")
    print(f"Ingestion time: {ingestion_seconds:.3f}s")
    print(f"Indexing time: {indexing_seconds:.3f}s")

    for name, value in metrics.items():
        if name.startswith("Hit@"):
            print(f"{name}: {value:.2%}")
        else:
            print(f"{name}: {value}")

    return output


def main():
    logging.basicConfig(level=logging.WARNING)

    if not PDFS_DIR.exists():
        raise FileNotFoundError(f"PDF directory missing: {PDFS_DIR}")

    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(
            f"Benchmark missing: {BENCHMARK_PATH}"
        )

    questions = load_benchmark()

    if not questions:
        raise RuntimeError("No answerable benchmark questions found.")

    print("DocuQuery MCP - Chunking Experiments")
    print("=" * 55)
    print(f"Answerable benchmark questions: {len(questions)}")
    print(f"Configurations: {len(CONFIGURATIONS)}")

    INDEX_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    experiment_results = []

    for config in CONFIGURATIONS:
        result = run_experiment(config, questions)
        experiment_results.append(result)

    summary = {
        "benchmark_questions": len(questions),
        "evaluation_type": "page-level retrieval",
        "experiments": [
            {
                "configuration": result["configuration"],
                "chunk_count": result["chunk_count"],
                "ingestion_seconds": result["ingestion_seconds"],
                "indexing_seconds": result["indexing_seconds"],
                "metrics": result["metrics"],
            }
            for result in experiment_results
        ],
    }

    detailed_output = {
        "summary": summary,
        "experiment_details": experiment_results,
    }

    output_path = RESULTS_DIR / "chunking_experiments.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(detailed_output, file, indent=2)

    print("\n" + "=" * 55)
    print("EXPERIMENT SUMMARY")
    print("=" * 55)

    for experiment in summary["experiments"]:
        config = experiment["configuration"]
        metrics = experiment["metrics"]

        print(
            f"\nChunk={config['chunk_size']}, "
            f"Overlap={config['chunk_overlap']}"
        )
        print(f"Chunks: {experiment['chunk_count']}")
        print(f"Hit@1: {metrics['Hit@1']:.2%}")
        print(f"Hit@3: {metrics['Hit@3']:.2%}")
        print(f"Hit@5: {metrics['Hit@5']:.2%}")
        print(f"MRR: {metrics['MRR']:.4f}")
        print(
            "Avg retrieval latency: "
            f"{metrics['average_retrieval_latency_ms']:.3f} ms"
        )

    print(f"\nDetailed report saved to: {output_path}")


if __name__ == "__main__":
    main()

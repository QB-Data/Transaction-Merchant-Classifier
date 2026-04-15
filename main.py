"""CLI entry point for the Transaction Merchant Classifier.

Usage:
    python main.py                          # Classify all sample transactions
    python main.py --input my_data.csv      # Classify your own CSV file
    python main.py --no-ml                  # Skip ML tier (faster, no model download)
    python main.py --text "AMZN MKTP US"    # Classify a single transaction
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from src.pipeline import ClassificationPipeline
from src.utils import save_json

OUTPUT_DIR = Path("output")
DATA_DIR = Path("data")


def load_transactions_from_csv(csv_path: Path) -> list[str]:
    """Read transaction descriptions from a CSV file.

    Expects a column called 'description'. Falls back to the third column
    if the header isn't found.
    """
    transactions = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            desc = row.get("description", "")
            if desc.strip():
                transactions.append(desc.strip())
    return transactions


def print_result(result) -> None:
    """Pretty-print a single classification result to the console."""
    tag = "MERCHANT" if result.is_merchant else "NON-MERCHANT"
    print(f"  {result.original_text}")
    print(f"    -> {result.merchant_name} | {result.category} > {result.sub_category}")
    print(f"    -> confidence: {result.confidence:.2f} | method: {result.method} | {tag}")
    print()


def print_metrics_summary(metrics) -> None:
    """Print a human-readable summary of pipeline performance."""
    total = metrics.total_transactions
    print("=" * 65)
    print("PIPELINE PERFORMANCE SUMMARY")
    print("=" * 65)
    print(f"  Total transactions:     {total}")
    print(f"  Processing time:        {metrics.processing_time_seconds:.2f}s")
    print(f"  Speed:                  {metrics.transactions_per_second:.0f} transactions/sec")
    print()
    print("  Classification breakdown:")
    print(f"    Tier 1 (Regex):       {metrics.regex_matches:>4}  ({_pct(metrics.regex_matches, total)})")
    print(f"    Tier 2 (Fuzzy):       {metrics.fuzzy_matches:>4}  ({_pct(metrics.fuzzy_matches, total)})")
    print(f"    Tier 3 (ML):          {metrics.ml_matches:>4}  ({_pct(metrics.ml_matches, total)})")
    print(f"    Unclassified:         {metrics.unclassified:>4}  ({_pct(metrics.unclassified, total)})")
    print(f"    Non-merchant:         {metrics.non_merchant_count:>4}  ({_pct(metrics.non_merchant_count, total)})")
    print()
    print("  Average confidence:")
    print(f"    Overall:  {metrics.avg_confidence:.4f}")
    print(f"    Regex:    {metrics.avg_confidence_regex:.4f}")
    print(f"    Fuzzy:    {metrics.avg_confidence_fuzzy:.4f}")
    print(f"    ML:       {metrics.avg_confidence_ml:.4f}")
    print()
    print("  Top categories:")
    sorted_cats = sorted(metrics.category_distribution.items(), key=lambda x: x[1], reverse=True)
    for cat, count in sorted_cats[:10]:
        print(f"    {cat:<25} {count:>4}  ({_pct(count, total)})")
    print("=" * 65)


def _pct(part: int, total: int) -> str:
    if total == 0:
        return "0.0%"
    return f"{part / total * 100:.1f}%"


def main():
    parser = argparse.ArgumentParser(
        description="Classify bank transaction descriptions into merchants and categories."
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=DATA_DIR / "sample_transactions.csv",
        help="Path to a CSV file with a 'description' column (default: sample data).",
    )
    parser.add_argument(
        "--text", "-t",
        type=str,
        help="Classify a single transaction text instead of a file.",
    )
    parser.add_argument(
        "--no-ml",
        action="store_true",
        help="Skip the ML tier (faster — no model download required).",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print every classification result (can be a lot of output).",
    )
    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    use_ml = not args.no_ml
    pipeline = ClassificationPipeline(use_ml=use_ml)

    # Single transaction mode
    if args.text:
        result = pipeline.classify_one(args.text)
        print()
        print_result(result)
        return

    # Batch mode
    csv_path = args.input
    if not csv_path.exists():
        print(f"Error: file not found — {csv_path}", file=sys.stderr)
        sys.exit(1)

    transactions = load_transactions_from_csv(csv_path)
    if not transactions:
        print(f"Error: no transactions found in {csv_path}", file=sys.stderr)
        sys.exit(1)

    print(f"\nClassifying {len(transactions)} transactions...")
    if not use_ml:
        print("(ML tier disabled — using regex + fuzzy matching only)\n")

    results, metrics = pipeline.classify_batch(transactions)

    # Print results if verbose
    if args.verbose:
        print()
        for r in results:
            print_result(r)

    # Print summary
    print_metrics_summary(metrics)

    # Save outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json([r.to_dict() for r in results], OUTPUT_DIR / "results.json")
    save_json(metrics.to_dict(), OUTPUT_DIR / "metrics.json")

    # Save summary CSV
    with open(OUTPUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["original_text", "merchant_name", "category", "sub_category", "confidence", "method", "is_merchant"])
        for r in results:
            writer.writerow([r.original_text, r.merchant_name, r.category, r.sub_category, r.confidence, r.method, r.is_merchant])

    print(f"\nResults saved to {OUTPUT_DIR}/")
    print(f"  - results.json   (detailed results)")
    print(f"  - summary.csv    (flat table)")
    print(f"  - metrics.json   (performance metrics)")


if __name__ == "__main__":
    main()

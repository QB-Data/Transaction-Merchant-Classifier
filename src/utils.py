"""Helper functions for confidence scoring, result formatting, and metrics."""

import json
import time
from dataclasses import dataclass, asdict, field
from typing import Optional
from pathlib import Path


@dataclass
class ClassificationResult:
    """The output of classifying a single transaction.

    Attributes:
        original_text: Raw description from the bank statement.
        merchant_name: Identified merchant (e.g. "Amazon", "Tesco").
        category: Broad spending category (e.g. "Groceries", "Transport").
        sub_category: More specific label (e.g. "Supermarket", "Coffee Shop").
        confidence: How sure the system is, from 0.0 to 1.0.
        method: Which tier made the call — "regex_rule", "fuzzy_match", or "ml_zero_shot".
        is_merchant: True if this is an actual merchant purchase (not a fee/transfer).
    """
    original_text: str
    merchant_name: str = "Unknown"
    category: str = "Unknown"
    sub_category: str = "Unknown"
    confidence: float = 0.0
    method: str = "unclassified"
    is_merchant: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PipelineMetrics:
    """Tracks how the pipeline performed across a batch of transactions.

    Captures counts per tier, average confidence, and processing speed
    so you can see exactly where the pipeline is strong and where it struggles.
    """
    total_transactions: int = 0
    regex_matches: int = 0
    fuzzy_matches: int = 0
    ml_matches: int = 0
    unclassified: int = 0
    non_merchant_count: int = 0
    avg_confidence: float = 0.0
    avg_confidence_regex: float = 0.0
    avg_confidence_fuzzy: float = 0.0
    avg_confidence_ml: float = 0.0
    processing_time_seconds: float = 0.0
    transactions_per_second: float = 0.0
    category_distribution: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def calculate_metrics(results: list[ClassificationResult], elapsed: float) -> PipelineMetrics:
    """Build a metrics summary from a list of classification results.

    Args:
        results: All ClassificationResult objects from a pipeline run.
        elapsed: Total wall-clock time in seconds.

    Returns:
        A PipelineMetrics object with counts, averages, and distributions.
    """
    metrics = PipelineMetrics()
    metrics.total_transactions = len(results)
    metrics.processing_time_seconds = round(elapsed, 3)

    if not results:
        return metrics

    conf_regex, conf_fuzzy, conf_ml = [], [], []
    all_conf = []

    for r in results:
        all_conf.append(r.confidence)
        cat = r.category
        metrics.category_distribution[cat] = metrics.category_distribution.get(cat, 0) + 1

        if not r.is_merchant:
            metrics.non_merchant_count += 1

        if r.method == "regex_rule":
            metrics.regex_matches += 1
            conf_regex.append(r.confidence)
        elif r.method == "fuzzy_match":
            metrics.fuzzy_matches += 1
            conf_fuzzy.append(r.confidence)
        elif r.method == "ml_zero_shot":
            metrics.ml_matches += 1
            conf_ml.append(r.confidence)
        else:
            metrics.unclassified += 1

    metrics.avg_confidence = round(sum(all_conf) / len(all_conf), 4)
    metrics.avg_confidence_regex = round(sum(conf_regex) / len(conf_regex), 4) if conf_regex else 0.0
    metrics.avg_confidence_fuzzy = round(sum(conf_fuzzy) / len(conf_fuzzy), 4) if conf_fuzzy else 0.0
    metrics.avg_confidence_ml = round(sum(conf_ml) / len(conf_ml), 4) if conf_ml else 0.0
    metrics.transactions_per_second = round(len(results) / elapsed, 2) if elapsed > 0 else 0.0

    return metrics


def save_json(data: dict | list, path: Path) -> None:
    """Write data to a JSON file with readable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

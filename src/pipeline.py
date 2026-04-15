"""Main classification pipeline — orchestrates the three-tier approach.

This is the core of the system. For each transaction it runs:

  Tier 1 (Regex)  →  known pattern? → done, high confidence
       ↓ no
  Tier 2 (Fuzzy)  →  close match?  → done, medium confidence
       ↓ no
  Tier 3 (ML)     →  best guess    → done, lower confidence

The pipeline is designed so that most transactions are caught early by the
fast, precise regex engine. The ML model only runs for the long tail of
unknown or ambiguous transactions.
"""

import logging
import time

from src.merchant_database import MerchantDatabase
from src.preprocessor import clean_transaction_text, remove_location_suffix
from src.regex_engine import classify_regex
from src.fuzzy_matcher import classify_fuzzy
from src.ml_classifier import MLClassifier
from src.utils import ClassificationResult, PipelineMetrics, calculate_metrics

logger = logging.getLogger(__name__)


class ClassificationPipeline:
    """Three-tier transaction classification pipeline.

    Args:
        use_ml: Whether to enable Tier 3 (ML). Set to False for fast mode
                that only uses regex + fuzzy matching.
    """

    def __init__(self, use_ml: bool = True):
        self.db = MerchantDatabase()
        self.ml_classifier = MLClassifier() if use_ml else None
        self.use_ml = use_ml

    def classify_one(self, raw_text: str) -> ClassificationResult:
        """Classify a single transaction description.

        Args:
            raw_text: The raw bank statement text.

        Returns:
            A ClassificationResult with merchant, category, and confidence.
        """
        cleaned = clean_transaction_text(raw_text)
        if not cleaned:
            return ClassificationResult(original_text=raw_text)

        # Tier 1: Regex rules
        result = classify_regex(cleaned, self.db)
        if result is not None:
            result.original_text = raw_text
            return result

        # Also try with location stripped (e.g. "GREGGS 1847 LONDON" → "GREGGS 1847")
        stripped = remove_location_suffix(cleaned)
        if stripped != cleaned:
            result = classify_regex(stripped, self.db)
            if result is not None:
                result.original_text = raw_text
                return result

        # Tier 2: Fuzzy matching
        result = classify_fuzzy(cleaned, self.db)
        if result is not None:
            result.original_text = raw_text
            return result

        # Tier 3: ML zero-shot classification
        if self.use_ml and self.ml_classifier is not None:
            result = self.ml_classifier.classify(cleaned)
            if result is not None:
                result.original_text = raw_text
                return result

        # Nothing matched — return unclassified
        return ClassificationResult(original_text=raw_text)

    def classify_batch(self, transactions: list[str]) -> tuple[list[ClassificationResult], PipelineMetrics]:
        """Classify a list of transaction descriptions and collect metrics.

        Args:
            transactions: List of raw bank statement text strings.

        Returns:
            A tuple of (results list, pipeline performance metrics).
        """
        start = time.time()
        results = []

        for i, txn in enumerate(transactions, 1):
            result = self.classify_one(txn)
            results.append(result)
            if i % 100 == 0:
                logger.info(f"Processed {i}/{len(transactions)} transactions...")

        elapsed = time.time() - start
        metrics = calculate_metrics(results, elapsed)

        logger.info(
            f"Done — {metrics.total_transactions} transactions in {elapsed:.2f}s "
            f"({metrics.transactions_per_second:.0f} txn/s)"
        )

        return results, metrics

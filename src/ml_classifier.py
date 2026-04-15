"""Tier 3: ML-based zero-shot classification for unknown transactions.

When both regex and fuzzy matching fail, this tier uses a pre-trained language
model (facebook/bart-large-mnli) to classify the transaction into a spending
category. It won't identify the specific merchant, but it can tell you
whether it's food, transport, entertainment, etc.

Also handles the special case of detecting non-merchant transactions —
things like bank fees, interest payments, and transfers that aren't purchases.

The model is loaded lazily (only when needed) and cached for reuse.
"""

import logging
from typing import Optional

from src.utils import ClassificationResult

logger = logging.getLogger(__name__)

# Categories the ML model can classify into
CANDIDATE_LABELS = [
    "Groceries and Supermarket",
    "Restaurant or Food and Drink",
    "Public Transport or Travel",
    "Online Shopping and Retail",
    "Subscription or Streaming Service",
    "Fuel or Petrol Station",
    "Fashion and Clothing",
    "Home and Electronics",
    "Utility Bill or Telecom",
    "Health and Pharmacy",
    "Entertainment and Leisure",
    "Bank Fee or Financial Charge",
    "Money Transfer or Payment",
    "Charity or Donation",
]

# Map ML labels back to our category taxonomy
LABEL_TO_CATEGORY = {
    "Groceries and Supermarket": ("Groceries", "Supermarket"),
    "Restaurant or Food and Drink": ("Food & Drink", "Restaurant"),
    "Public Transport or Travel": ("Transport", "Public Transport"),
    "Online Shopping and Retail": ("Online Retail", "General Marketplace"),
    "Subscription or Streaming Service": ("Subscriptions", "Streaming Video"),
    "Fuel or Petrol Station": ("Fuel", "Petrol Station"),
    "Fashion and Clothing": ("Fashion & Clothing", "High Street"),
    "Home and Electronics": ("Home & Electronics", "Department Store"),
    "Utility Bill or Telecom": ("Utilities", "Energy"),
    "Health and Pharmacy": ("Health & Beauty", "Pharmacy"),
    "Entertainment and Leisure": ("Entertainment", "Leisure"),
    "Bank Fee or Financial Charge": ("Financial Services", "Bank Fee"),
    "Money Transfer or Payment": ("Financial Services", "Transfer"),
    "Charity or Donation": ("Charity", "Donation"),
}

# Labels that indicate the transaction is NOT a merchant purchase
NON_MERCHANT_LABELS = {"Bank Fee or Financial Charge", "Money Transfer or Payment"}


class MLClassifier:
    """Zero-shot text classifier using a Hugging Face transformer model.

    The model is loaded the first time classify() is called. This avoids
    slow startup when the ML tier isn't needed (most transactions are
    caught by regex or fuzzy matching).
    """

    def __init__(self):
        self._pipeline = None

    def _load_model(self) -> bool:
        """Load the zero-shot classification model. Returns False if it fails."""
        try:
            from transformers import pipeline
            logger.info("Loading zero-shot classification model (this may take a moment)...")
            self._pipeline = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
            )
            logger.info("Model loaded successfully.")
            return True
        except Exception as e:
            logger.warning(f"Could not load ML model: {e}")
            logger.warning("Tier 3 (ML classification) will be skipped.")
            return False

    def classify(self, text: str) -> Optional[ClassificationResult]:
        """Classify a transaction using zero-shot ML inference.

        Args:
            text: Cleaned transaction description.

        Returns:
            A ClassificationResult, or None if the model isn't available.
        """
        if self._pipeline is None:
            if not self._load_model():
                return None

        try:
            output = self._pipeline(text, CANDIDATE_LABELS, multi_label=False)
        except Exception as e:
            logger.error(f"ML inference failed for '{text}': {e}")
            return None

        top_label = output["labels"][0]
        top_score = round(output["scores"][0], 4)

        # Cap ML confidence at 0.93 — it's less precise than rule-based methods
        confidence = min(top_score, 0.93)

        category, sub_category = LABEL_TO_CATEGORY.get(
            top_label, ("Unknown", "Unknown")
        )
        is_merchant = top_label not in NON_MERCHANT_LABELS

        return ClassificationResult(
            original_text=text,
            merchant_name="Unknown",
            category=category,
            sub_category=sub_category,
            confidence=confidence,
            method="ml_zero_shot",
            is_merchant=is_merchant,
        )

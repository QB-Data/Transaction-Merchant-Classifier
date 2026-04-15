"""Tier 2: Fuzzy string matching for merchant identification.

When the regex engine doesn't find an exact pattern match, fuzzy matching
tries to identify the merchant by comparing the transaction text against
a database of known merchant names.

This handles cases like misspellings, OCR errors, or unusual formatting
that the regex rules don't cover. Uses the rapidfuzz library for fast
approximate string matching.
"""

from typing import Optional

from rapidfuzz import fuzz, process, utils as rfutils

from src.merchant_database import MerchantDatabase
from src.utils import ClassificationResult


# Minimum fuzzy match score (0-100) to accept a match
FUZZY_THRESHOLD = 65


def classify_fuzzy(
    text: str,
    db: MerchantDatabase,
    threshold: int = FUZZY_THRESHOLD,
) -> Optional[ClassificationResult]:
    """Try to match a transaction to a merchant using fuzzy string comparison.

    Extracts the merchant-like portion of the text (strips trailing numbers
    and codes), then compares against all known merchant display names.

    Args:
        text: Cleaned transaction description.
        db: The loaded merchant database.
        threshold: Minimum score (0-100) to consider a match valid.

    Returns:
        A ClassificationResult if a good match is found, or None.
    """
    merchant_names = db.get_merchant_names()
    if not merchant_names:
        return None

    # Extract the most merchant-like portion — strip trailing numbers/codes
    query = _extract_merchant_portion(text)
    if len(query) < 3:
        return None

    # Find the best match using token_set_ratio (handles word reordering)
    # processor=rfutils.default_process lowercases and strips punctuation
    result = process.extractOne(
        query,
        merchant_names,
        scorer=fuzz.token_set_ratio,
        score_cutoff=threshold,
        processor=rfutils.default_process,
    )

    if result is None:
        return None

    matched_name, score, _ = result
    merchant = db.get_merchant_by_display_name(matched_name)
    if merchant is None:
        return None

    # Convert 0-100 score to 0.0-1.0 confidence, capped at 0.94
    confidence = min(round(score / 100, 2), 0.94)

    return ClassificationResult(
        original_text=text,
        merchant_name=merchant.display_name,
        category=merchant.category,
        sub_category=merchant.sub_category,
        confidence=confidence,
        method="fuzzy_match",
        is_merchant=True,
    )


def _extract_merchant_portion(text: str) -> str:
    """Pull out the part of a transaction description most likely to be the merchant name.

    Strips common prefixes (SQ *, PP*, etc.) and trailing noise (store numbers,
    location codes) to improve fuzzy match accuracy.
    """
    import re

    cleaned = text

    # Remove payment platform prefixes
    cleaned = re.sub(r"^(SQ\s*\*|PP\*|CRV\*|GOOGLE\s*\*|MICROSOFT\s*\*|PSN\s*\*)\s*", "", cleaned)

    # Remove trailing store/reference numbers (must contain digits)
    cleaned = re.sub(r"\s+\d{2,}$", "", cleaned)
    cleaned = re.sub(r"\s+(?=[A-Z0-9]*\d)[A-Z0-9]{8,}$", "", cleaned)
    cleaned = re.sub(r"\s*\*\s*[A-Z0-9]+$", "", cleaned)

    return cleaned.strip()

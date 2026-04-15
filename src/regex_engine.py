"""Tier 1: Regex-based merchant classification.

This is the first and fastest tier. It checks the cleaned transaction text
against a library of known merchant patterns. If a pattern matches, we know
with high confidence which merchant it is — no ML needed.

Handles common bank statement quirks:
  - Truncated names like "SAINSBURYS S/MKT"
  - Reference codes appended: "TESCO STORES 2791"
  - Platform prefixes: "SQ *", "PP*", "CRV*"
  - URL-style names: "NETFLIX.COM", "APPLE.COM/BILL"
"""

from typing import Optional

from src.merchant_database import MerchantDatabase
from src.utils import ClassificationResult


def classify_regex(text: str, db: MerchantDatabase) -> Optional[ClassificationResult]:
    """Try to match a transaction against known merchant regex patterns.

    Checks non-merchant patterns first (fees, interest, transfers) because
    these should never be labelled as a merchant purchase. Then checks
    merchant patterns in order.

    Args:
        text: Cleaned, uppercased transaction description.
        db: The loaded merchant database with compiled patterns.

    Returns:
        A ClassificationResult if matched, or None if no pattern hit.
    """
    # Check non-merchant patterns first (bank fees, interest, transfers)
    for nm in db.non_merchants:
        if nm.pattern.search(text):
            return ClassificationResult(
                original_text=text,
                merchant_name=nm.display,
                category=nm.category,
                sub_category=nm.sub_category,
                confidence=0.98,
                method="regex_rule",
                is_merchant=False,
            )

    # Check merchant patterns
    for merchant in db.merchants:
        for pattern in merchant.patterns:
            if pattern.search(text):
                return ClassificationResult(
                    original_text=text,
                    merchant_name=merchant.display_name,
                    category=merchant.category,
                    sub_category=merchant.sub_category,
                    confidence=0.97,
                    method="regex_rule",
                    is_merchant=True,
                )

    return None

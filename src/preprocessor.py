"""Text cleaning and normalisation for raw bank transaction descriptions.

Bank statements are messy — truncated merchant names, random reference codes,
and inconsistent formatting. This module standardises text before classification.
"""

import re
from typing import Optional


def clean_transaction_text(raw_text: str) -> str:
    """Clean and normalise a raw transaction description.

    Steps:
        1. Uppercase everything for consistent matching
        2. Strip card payment prefixes (e.g. "CARD PAYMENT TO", "VISA DEBIT")
        3. Remove contactless indicators (e.g. "CL *")
        4. Collapse whitespace
        5. Strip trailing reference codes and dates

    Args:
        raw_text: The raw description from a bank statement.

    Returns:
        Cleaned, normalised text ready for classification.
    """
    if not raw_text or not raw_text.strip():
        return ""

    text = raw_text.upper().strip()

    # Remove common card payment prefixes
    prefixes = [
        r"^CARD PAYMENT TO\s+",
        r"^VISA DEBIT\s+",
        r"^MASTERCARD\s+",
        r"^CONTACTLESS\s+",
        r"^DEBIT CARD\s+",
        r"^PURCHASE\s+",
        r"^POS\s+",
    ]
    for prefix in prefixes:
        text = re.sub(prefix, "", text)

    # Remove contactless indicator prefix
    text = re.sub(r"^CL\s*\*\s*", "", text)

    # Remove trailing date patterns like "01MAR", "15JAN24"
    text = re.sub(r"\s+\d{2}[A-Z]{3}\d{0,2}\s*$", "", text)

    # Remove trailing pure numeric reference codes (6+ digits)
    text = re.sub(r"\s+\d{6,}\s*$", "", text)

    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()

    return text


def extract_amount_hint(raw_text: str) -> Optional[float]:
    """Try to pull a monetary amount from the description, if embedded.

    Some statement lines include the amount in the text itself (rare but happens
    with certain banks). Returns None if no amount is found.
    """
    match = re.search(r"[£$]\s*(\d+\.?\d{0,2})", raw_text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def remove_location_suffix(text: str) -> str:
    """Strip common UK city/town names from the end of a transaction description.

    Useful for matching "GREGGS 1847 LONDON" to just "GREGGS 1847".
    """
    cities = [
        "LONDON", "MANCHESTER", "BIRMINGHAM", "LEEDS", "LIVERPOOL",
        "BRISTOL", "EDINBURGH", "GLASGOW", "CARDIFF", "BELFAST",
        "NEWCASTLE", "SHEFFIELD", "NOTTINGHAM", "LEICESTER", "OXFORD",
        "CAMBRIDGE", "BRIGHTON", "READING", "SOUTHAMPTON", "YORK",
        "BATH", "EXETER", "NORWICH", "COVENTRY", "HULL",
    ]
    for city in cities:
        text = re.sub(rf"\s+{city}\s*$", "", text)
    return text

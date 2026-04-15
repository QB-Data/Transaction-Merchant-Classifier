"""Loads and manages the merchant pattern database.

The merchant database is a JSON file containing known merchants, their regex
patterns, categories, and non-merchant patterns (fees, transfers, etc.).
This module provides a clean interface for the rest of the pipeline to query it.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class MerchantEntry:
    """A single merchant with its matching patterns and metadata."""
    name: str
    display_name: str
    patterns: list[re.Pattern]
    category: str
    sub_category: str


@dataclass
class NonMerchantEntry:
    """A pattern for transactions that aren't merchant purchases (fees, interest, etc.)."""
    pattern: re.Pattern
    category: str
    sub_category: str
    display: str


class MerchantDatabase:
    """In-memory store of merchant patterns, loaded from merchants_db.json.

    Compiles all regex patterns once at load time so lookups are fast.
    Separates real merchants from non-merchant transactions (bank fees, transfers).
    """

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            db_path = Path(__file__).parent.parent / "data" / "merchants_db.json"

        self.merchants: list[MerchantEntry] = []
        self.non_merchants: list[NonMerchantEntry] = []
        self._load(db_path)

    def _load(self, db_path: Path) -> None:
        """Read the JSON file and compile all patterns into regex objects."""
        with open(db_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for m in data.get("merchants", []):
            compiled = [re.compile(p, re.IGNORECASE) for p in m["patterns"]]
            self.merchants.append(MerchantEntry(
                name=m["name"],
                display_name=m["display_name"],
                patterns=compiled,
                category=m["category"],
                sub_category=m["sub_category"],
            ))

        for nm in data.get("non_merchant_patterns", []):
            self.non_merchants.append(NonMerchantEntry(
                pattern=re.compile(nm["pattern"], re.IGNORECASE),
                category=nm["category"],
                sub_category=nm["sub_category"],
                display=nm["display"],
            ))

    def get_merchant_names(self) -> list[str]:
        """Return all known merchant display names (used by fuzzy matching)."""
        return [m.display_name for m in self.merchants]

    def get_merchant_by_display_name(self, name: str) -> Optional[MerchantEntry]:
        """Look up a merchant entry by its display name."""
        for m in self.merchants:
            if m.display_name.lower() == name.lower():
                return m
        return None

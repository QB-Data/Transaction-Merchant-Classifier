"""Tests for Tier 2 fuzzy string matching."""

import pytest

from src.merchant_database import MerchantDatabase
from src.fuzzy_matcher import classify_fuzzy, _extract_merchant_portion


@pytest.fixture(scope="module")
def db():
    return MerchantDatabase()


class TestFuzzyMatching:
    """Verify fuzzy matching catches near-misses that regex won't."""

    def test_misspelled_starbucks(self, db):
        # "STARBUKS" alone matches Starbucks cleanly
        result = classify_fuzzy("STARBUKS", db)
        assert result is not None
        assert result.merchant_name == "Starbucks"
        assert result.method == "fuzzy_match"
        assert result.confidence <= 0.94

    def test_partial_mcdonalds(self, db):
        result = classify_fuzzy("MCDONALD RESTAURANT", db)
        assert result is not None
        assert "McDonald" in result.merchant_name

    def test_costa_variation(self, db):
        result = classify_fuzzy("COSTA COFFE SHOP", db)
        assert result is not None
        assert "Costa" in result.merchant_name

    def test_short_text_returns_none(self, db):
        result = classify_fuzzy("AB", db)
        assert result is None

    def test_complete_gibberish_returns_none(self, db):
        result = classify_fuzzy("ZZXXYYQQWW", db, threshold=85)
        assert result is None


class TestExtractMerchantPortion:
    def test_strips_sq_prefix(self):
        assert _extract_merchant_portion("SQ *COSTA COFFEE") == "COSTA COFFEE"

    def test_strips_pp_prefix(self):
        result = _extract_merchant_portion("PP*EBAY PURCHASE")
        assert "EBAY" in result

    def test_strips_trailing_numbers(self):
        result = _extract_merchant_portion("GREGGS 1847")
        assert result == "GREGGS"

    def test_strips_trailing_reference(self):
        result = _extract_merchant_portion("TESCO STORES*A2B3C4D5E6")
        assert "TESCO" in result

    def test_plain_text_unchanged(self):
        assert _extract_merchant_portion("COSTA COFFEE") == "COSTA COFFEE"

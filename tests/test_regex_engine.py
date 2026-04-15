"""Tests for Tier 1 regex-based merchant classification."""

import pytest

from src.merchant_database import MerchantDatabase
from src.regex_engine import classify_regex


@pytest.fixture(scope="module")
def db():
    return MerchantDatabase()


class TestRegexMerchantMatching:
    """Verify that known merchant patterns are correctly identified."""

    def test_amazon_mktp(self, db):
        result = classify_regex("AMZN MKTP US*2K7X9", db)
        assert result is not None
        assert result.merchant_name == "Amazon"
        assert result.category == "Online Retail"
        assert result.confidence >= 0.95

    def test_tesco_stores(self, db):
        result = classify_regex("TESCO STORES 2791 LONDON", db)
        assert result is not None
        assert result.merchant_name == "Tesco"
        assert result.category == "Groceries"

    def test_uber_trip(self, db):
        result = classify_regex("UBER *TRIP HELP.UBER.COM", db)
        assert result is not None
        assert result.merchant_name == "Uber"
        assert result.category == "Transport"

    def test_netflix_url(self, db):
        result = classify_regex("NETFLIX.COM 866-579-7172", db)
        assert result is not None
        assert result.merchant_name == "Netflix"
        assert result.category == "Subscriptions"

    def test_sainsburys_truncated(self, db):
        result = classify_regex("SAINSBURYS S/MKT 1234", db)
        assert result is not None
        assert result.merchant_name == "Sainsbury's"

    def test_trainline_prefix(self, db):
        result = classify_regex("CRV*TRAINLINE 12345", db)
        assert result is not None
        assert result.merchant_name == "Trainline"

    def test_ebay_paypal_prefix(self, db):
        result = classify_regex("PP*EBAY PURCHASE", db)
        assert result is not None
        assert result.merchant_name == "eBay"

    def test_mcdonalds(self, db):
        result = classify_regex("MCDONALDS REST 1192", db)
        assert result is not None
        assert result.merchant_name == "McDonald's"

    def test_apple_billing(self, db):
        result = classify_regex("APPLE.COM/BILL", db)
        assert result is not None
        assert result.merchant_name == "Apple"

    def test_tfl_transport(self, db):
        result = classify_regex("TFL TRAVEL CH TFL.GOV.UK", db)
        assert result is not None
        assert result.merchant_name == "Transport for London"

    def test_greggs_with_store_number(self, db):
        result = classify_regex("GREGGS 1847 LONDON", db)
        assert result is not None
        assert result.merchant_name == "Greggs"

    def test_spotify_with_code(self, db):
        result = classify_regex("SPOTIFY P1A2B3C4D5", db)
        assert result is not None
        assert result.merchant_name == "Spotify"

    def test_bp_petrol(self, db):
        result = classify_regex("BP PETROL STATION M25", db)
        assert result is not None
        assert result.merchant_name == "BP"
        assert result.category == "Fuel"

    def test_google_cloud(self, db):
        result = classify_regex("GOOGLE *CLOUD SVCS", db)
        assert result is not None
        assert result.merchant_name == "Google"


class TestRegexNonMerchant:
    """Verify non-merchant transactions are flagged correctly."""

    def test_interest_payment(self, db):
        result = classify_regex("INTEREST PAYMENT", db)
        assert result is not None
        assert result.is_merchant is False
        assert result.category == "Financial Services"

    def test_overdraft_fee(self, db):
        result = classify_regex("OVERDRAFT FEE", db)
        assert result is not None
        assert result.is_merchant is False

    def test_foreign_txn_fee(self, db):
        result = classify_regex("3427 01MAR FOREIGN TXN FEE", db)
        assert result is not None
        assert result.is_merchant is False
        assert "Foreign" in result.sub_category

    def test_atm_withdrawal(self, db):
        result = classify_regex("ATM WITHDRAWAL LONDON", db)
        assert result is not None
        assert result.is_merchant is False

    def test_faster_payment(self, db):
        result = classify_regex("FASTER PAYMENT TO J SMITH", db)
        assert result is not None
        assert result.is_merchant is False

    def test_standing_order(self, db):
        result = classify_regex("STANDING ORDER RENT", db)
        assert result is not None
        assert result.is_merchant is False


class TestRegexNoMatch:
    """Verify that genuinely unknown text returns None."""

    def test_random_text(self, db):
        result = classify_regex("XYZZY FOOBAR 9999", db)
        assert result is None

    def test_empty_text(self, db):
        result = classify_regex("", db)
        assert result is None

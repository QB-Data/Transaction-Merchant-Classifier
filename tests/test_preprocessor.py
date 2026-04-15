"""Tests for transaction text cleaning and normalisation."""

from src.preprocessor import clean_transaction_text, remove_location_suffix, extract_amount_hint


class TestCleanTransactionText:
    def test_basic_uppercase(self):
        assert clean_transaction_text("amazon purchase") == "AMAZON PURCHASE"

    def test_strips_card_payment_prefix(self):
        result = clean_transaction_text("CARD PAYMENT TO TESCO STORES 2791")
        assert result == "TESCO STORES 2791"

    def test_strips_visa_debit_prefix(self):
        result = clean_transaction_text("VISA DEBIT SAINSBURYS LOCAL")
        assert result == "SAINSBURYS LOCAL"

    def test_strips_contactless_indicator(self):
        result = clean_transaction_text("CL *COSTA COFFEE")
        assert result == "COSTA COFFEE"

    def test_strips_trailing_date_pattern(self):
        result = clean_transaction_text("SOME MERCHANT 01MAR")
        assert result == "SOME MERCHANT"

    def test_strips_trailing_long_reference(self):
        result = clean_transaction_text("TESCO STORES 123456789")
        assert result == "TESCO STORES"

    def test_collapses_whitespace(self):
        result = clean_transaction_text("GREGGS   1847   LONDON")
        assert result == "GREGGS 1847 LONDON"

    def test_empty_string(self):
        assert clean_transaction_text("") == ""

    def test_none_like_empty(self):
        assert clean_transaction_text("   ") == ""

    def test_preserves_merchant_with_star(self):
        result = clean_transaction_text("UBER *TRIP HELP.UBER.COM")
        assert "UBER" in result
        assert "TRIP" in result

    def test_preserves_url_style(self):
        result = clean_transaction_text("NETFLIX.COM 866-579-7172")
        assert "NETFLIX.COM" in result


class TestRemoveLocationSuffix:
    def test_removes_london(self):
        assert remove_location_suffix("GREGGS 1847 LONDON") == "GREGGS 1847"

    def test_removes_manchester(self):
        assert remove_location_suffix("COSTA COFFEE MANCHESTER") == "COSTA COFFEE"

    def test_no_city_unchanged(self):
        assert remove_location_suffix("TESCO STORES 2791") == "TESCO STORES 2791"

    def test_city_in_middle_unchanged(self):
        # Only removes trailing city names
        result = remove_location_suffix("LONDON TESCO")
        assert result == "LONDON TESCO"


class TestExtractAmountHint:
    def test_pound_sign(self):
        assert extract_amount_hint("PURCHASE £29.99") == 29.99

    def test_dollar_sign(self):
        assert extract_amount_hint("AMZN $15.50") == 15.50

    def test_no_amount(self):
        assert extract_amount_hint("TESCO STORES 2791") is None

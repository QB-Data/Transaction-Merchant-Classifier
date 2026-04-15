"""Integration tests for the full classification pipeline.

These tests run the complete three-tier pipeline (with ML disabled for speed)
and verify end-to-end behaviour.
"""

import pytest

from src.pipeline import ClassificationPipeline


@pytest.fixture(scope="module")
def pipeline():
    """Pipeline with ML disabled — tests run fast without downloading a model."""
    return ClassificationPipeline(use_ml=False)


class TestPipelineClassification:
    """End-to-end tests: raw text in, classification result out."""

    def test_amazon_classified(self, pipeline):
        result = pipeline.classify_one("AMZN MKTP US*2K7X9")
        assert result.merchant_name == "Amazon"
        assert result.category == "Online Retail"
        assert result.confidence > 0.9

    def test_tesco_with_prefix(self, pipeline):
        result = pipeline.classify_one("CARD PAYMENT TO TESCO STORES 2791")
        assert result.merchant_name == "Tesco"
        assert result.category == "Groceries"

    def test_uber_trip(self, pipeline):
        result = pipeline.classify_one("UBER *TRIP HELP.UBER.COM")
        assert result.merchant_name == "Uber"

    def test_netflix(self, pipeline):
        result = pipeline.classify_one("NETFLIX.COM 866-579-7172")
        assert result.merchant_name == "Netflix"
        assert result.category == "Subscriptions"

    def test_interest_non_merchant(self, pipeline):
        result = pipeline.classify_one("INTEREST PAYMENT")
        assert result.is_merchant is False
        assert result.category == "Financial Services"

    def test_foreign_fee(self, pipeline):
        result = pipeline.classify_one("3427 01MAR FOREIGN TXN FEE")
        assert result.is_merchant is False

    def test_greggs_with_location(self, pipeline):
        result = pipeline.classify_one("GREGGS 1847 LONDON")
        assert result.merchant_name == "Greggs"

    def test_contactless_prefix_stripped(self, pipeline):
        result = pipeline.classify_one("CL *COSTA COFFEE LONDON")
        assert "Costa" in result.merchant_name

    def test_empty_input(self, pipeline):
        result = pipeline.classify_one("")
        assert result.merchant_name == "Unknown"
        assert result.confidence == 0.0

    def test_original_text_preserved(self, pipeline):
        raw = "VISA DEBIT SAINSBURYS LOCAL"
        result = pipeline.classify_one(raw)
        assert result.original_text == raw


class TestPipelineBatch:
    """Test batch processing and metrics generation."""

    def test_batch_returns_correct_count(self, pipeline):
        txns = ["TESCO STORES 2791", "NETFLIX.COM", "INTEREST PAYMENT"]
        results, metrics = pipeline.classify_batch(txns)
        assert len(results) == 3
        assert metrics.total_transactions == 3

    def test_batch_metrics_sum(self, pipeline):
        txns = [
            "TESCO STORES 2791",
            "NETFLIX.COM 866579",
            "INTEREST PAYMENT",
            "AMZN MKTP US*2K7X9",
        ]
        results, metrics = pipeline.classify_batch(txns)
        classified = metrics.regex_matches + metrics.fuzzy_matches + metrics.ml_matches + metrics.unclassified
        assert classified == metrics.total_transactions

    def test_batch_processing_speed_recorded(self, pipeline):
        txns = ["TESCO STORES 2791"] * 10
        _, metrics = pipeline.classify_batch(txns)
        assert metrics.processing_time_seconds >= 0
        assert metrics.transactions_per_second > 0

"""Tests for Stage 3: Post-processing."""

import pytest

from src.config import Config, OllamaConfig, ConfidenceThresholds
from src.models import DeidMode, DeidResult, PHICategory, PHIFinding
from src.stage3_postprocess import run_postprocess
from src.utils import apply_replacements, merge_overlapping_spans


def _make_config(mode: str = "limited_dataset") -> Config:
    return Config(
        deid_mode=DeidMode(mode),
        provider_names_are_phi=True,
        confidence_thresholds=ConfidenceThresholds(),
        ollama=OllamaConfig(),
    )


def _f(text, start, end, category, confidence=0.9, stage="ner"):
    return PHIFinding(
        text=text, start=start, end=end,
        category=PHICategory(category), confidence=confidence,
        reasoning="test", stage=stage,
    )


class TestOverlappingSpanResolution:
    def test_overlapping_keeps_higher_confidence(self):
        findings = [
            _f("John Smith", 0, 10, "NAME", confidence=0.9),
            _f("Smith", 5, 10, "NAME", confidence=0.7),
        ]
        merged = merge_overlapping_spans(findings)
        assert len(merged) == 1
        assert merged[0].text == "John Smith"

    def test_non_overlapping_preserved(self):
        findings = [
            _f("John", 0, 4, "NAME"),
            _f("212-555-1234", 20, 32, "PHONE"),
        ]
        merged = merge_overlapping_spans(findings)
        assert len(merged) == 2


class TestReplacementTags:
    def test_basic_replacement(self):
        text = "Patient John Smith was admitted."
        findings = [_f("John Smith", 8, 18, "NAME")]
        result = apply_replacements(text, findings)
        assert result == "Patient [NAME] was admitted."

    def test_multiple_replacements(self):
        text = "John Smith, SSN 123-45-6789, was seen."
        findings = [
            _f("John Smith", 0, 10, "NAME"),
            _f("123-45-6789", 16, 27, "SSN"),
        ]
        result = apply_replacements(text, findings)
        assert result == "[NAME], SSN [SSN], was seen."

    def test_reverse_order_preserves_offsets(self):
        text = "A John B Mary C"
        findings = [
            _f("John", 2, 6, "NAME"),
            _f("Mary", 9, 13, "NAME"),
        ]
        result = apply_replacements(text, findings)
        assert result == "A [NAME] B [NAME] C"


class TestSafeHarborDateTransform:
    def test_date_to_year(self):
        text = "Admitted on 01/15/2024 and discharged 01/20/2024."
        findings = [
            _f("01/15/2024", 12, 22, "DATE"),
            _f("01/20/2024", 37, 47, "DATE"),
        ]
        result = run_postprocess(text, findings, _make_config("safe_harbor"))
        assert "2024" in result.deidentified_text
        assert "01/15" not in result.deidentified_text
        assert "01/20" not in result.deidentified_text

    def test_iso_date_to_year(self):
        text = "Procedure date: 2024-01-15."
        findings = [_f("2024-01-15", 16, 26, "DATE")]
        result = run_postprocess(text, findings, _make_config("safe_harbor"))
        assert "2024" in result.deidentified_text
        assert "01-15" not in result.deidentified_text


class TestSafeHarborAgeRedaction:
    def test_age_90_plus_redacted(self):
        text = "92-year-old male presents with chest pain."
        # Include an AGE_90PLUS finding
        findings = [_f("92-year-old", 0, 11, "AGE_90PLUS")]
        result = run_postprocess(text, findings, _make_config("safe_harbor"))
        assert "[AGE_90PLUS]" in result.deidentified_text
        assert "92" not in result.deidentified_text

    def test_age_below_90_not_redacted(self):
        text = "85-year-old female with COPD."
        result = run_postprocess(text, [], _make_config("safe_harbor"))
        assert "85-year-old" in result.deidentified_text


class TestLimitedDatasetRetention:
    def test_dates_retained(self):
        text = "Admitted 01/15/2024, discharged 01/20/2024."
        # No date findings in limited_dataset (they're filtered in stage1)
        result = run_postprocess(text, [], _make_config("limited_dataset"))
        assert "01/15/2024" in result.deidentified_text
        assert "01/20/2024" in result.deidentified_text


class TestAuditRecord:
    def test_result_has_required_fields(self):
        text = "Patient John Smith was admitted."
        findings = [_f("John Smith", 8, 18, "NAME")]
        result = run_postprocess(text, findings, _make_config())
        assert isinstance(result, DeidResult)
        assert result.original_text == text
        assert result.deidentified_text == "Patient [NAME] was admitted."
        assert len(result.findings) >= 1
        assert result.mode == DeidMode.LIMITED_DATASET
        assert result.timestamp is not None

    def test_empty_note(self):
        result = run_postprocess("", [], _make_config())
        assert result.deidentified_text == ""
        assert result.findings == []


class TestConsistencyCheck:
    def test_missed_ssn_caught(self):
        text = "Patient info: 999-88-7777 on file."
        # No Stage 1/2 findings — consistency check should catch it
        result = run_postprocess(text, [], _make_config())
        assert "[SSN]" in result.deidentified_text

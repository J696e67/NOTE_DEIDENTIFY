"""Integration tests for the full pipeline using CLAUDE.md edge cases.

All tests mock the Ollama LLM call (Stage 2) so they run without Ollama.
Stage 1 (NER) and Stage 3 (post-process) run for real.
"""

from unittest.mock import patch

import pytest

from src.config import Config, OllamaConfig, ConfidenceThresholds
from src.models import DeidMode, PHICategory
from src.pipeline import deidentify, deidentify_batch, main
from src.models import NoteInput


def _make_config(mode: str = "limited_dataset", provider_phi: bool = True) -> Config:
    return Config(
        deid_mode=DeidMode(mode),
        mrn_patterns=[r'\b\d{7,10}\b', r'\bMRN[:\s]?\d{6,}\b'],
        provider_names_are_phi=provider_phi,
        confidence_thresholds=ConfidenceThresholds(),
        ollama=OllamaConfig(),
    )


# Mock out Stage 2 (LLM) for all tests — return empty findings
@pytest.fixture(autouse=True)
def mock_ollama():
    with patch("src.pipeline.run_stage2", return_value=[]):
        yield


class TestEdgeCase1_NamesInNarrative:
    """Names embedded in narrative → name removed, city retained (limited_dataset)."""

    def test_daughter_name_removed(self):
        text = "Patient's daughter Jennifer flew in from Boston to be at bedside."
        result = deidentify(text, _make_config("limited_dataset"))
        assert "Jennifer" not in result.deidentified_text
        assert "[NAME]" in result.deidentified_text


class TestEdgeCase2_ProviderNames:
    """Provider names → configurable."""

    def test_provider_flagged_when_phi(self):
        text = "Discussed with Dr. Sarah Chen, attending cardiologist."
        result = deidentify(text, _make_config(provider_phi=True))
        # Should have provider or name finding
        has_provider = any(
            f.category in (PHICategory.PROVIDER, PHICategory.NAME)
            for f in result.findings
        )
        assert has_provider

    def test_provider_not_flagged_when_off(self):
        text = "Discussed with Dr. Sarah Chen, attending cardiologist."
        result = deidentify(text, _make_config(provider_phi=False))
        provider_findings = [
            f for f in result.findings if f.category == PHICategory.PROVIDER
        ]
        assert len(provider_findings) == 0


class TestEdgeCase3_DatesLimitedDataset:
    """Dates are NOT PHI in Limited Dataset."""

    def test_dates_retained(self):
        text = "Patient was admitted on 01/15/2024 and discharged 01/20/2024."
        result = deidentify(text, _make_config("limited_dataset"))
        assert "01/15/2024" in result.deidentified_text
        assert "01/20/2024" in result.deidentified_text


class TestEdgeCase4_AgeLimitedDataset:
    """Age is NOT PHI in Limited Dataset (even 89+)."""

    def test_age_92_retained(self):
        text = "92-year-old male presents with chest pain."
        result = deidentify(text, _make_config("limited_dataset"))
        assert "92-year-old" in result.deidentified_text


class TestEdgeCase5_MRN:
    """SSN or MRN buried in text → redacted."""

    def test_mrn_redacted(self):
        text = "Per records (MRN 1234567), patient has history of diabetes."
        result = deidentify(text, _make_config())
        assert "1234567" not in result.deidentified_text
        assert "[MRN]" in result.deidentified_text


class TestEdgeCase6_MixedClinicalPHI:
    """Mixed: keep clinical, remove identifier."""

    def test_name_removed_clinical_kept(self):
        text = "Patient John Smith, DOB 03/15/1950, diagnosed with CHF stage III."
        result = deidentify(text, _make_config("limited_dataset"))
        # Name removed
        assert "John Smith" not in result.deidentified_text
        # Date retained (limited dataset)
        assert "03/15/1950" in result.deidentified_text
        # Clinical content retained
        assert "CHF stage III" in result.deidentified_text


class TestEdgeCase7_EmailURL:
    """Email and URL → redacted."""

    def test_email_redacted(self):
        text = "Follow up via john.smith@hospital.org for results."
        result = deidentify(text, _make_config())
        assert "john.smith@hospital.org" not in result.deidentified_text
        assert "[EMAIL]" in result.deidentified_text

    def test_url_redacted(self):
        text = "See portal at https://myhealth.hospital.org/patient/12345 for records."
        result = deidentify(text, _make_config())
        assert "myhealth.hospital.org" not in result.deidentified_text
        assert "[URL]" in result.deidentified_text


class TestEdgeCase8_ClinicalContent:
    """Do NOT over-redact clinical content."""

    def test_medications_not_touched(self):
        text = "Patient on metoprolol 25mg BID, lisinopril 10mg daily."
        result = deidentify(text, _make_config())
        assert "metoprolol" in result.deidentified_text
        assert "lisinopril" in result.deidentified_text
        assert "BID" in result.deidentified_text


class TestEdgeCase9_DeviceSerial:
    """Device serial number → redacted, date retained in limited_dataset."""

    def test_device_id_redacted(self):
        text = "Medtronic pacemaker S/N ABC123456 implanted 2023-06-15."
        result = deidentify(text, _make_config("limited_dataset"))
        assert "[DEVICE_ID]" in result.deidentified_text


class TestEdgeCase10_PhotoReference:
    """Photo/image references → flagged."""

    def test_full_face_photo(self):
        text = "See attached full-face photo from 2024-01-10 showing facial droop."
        result = deidentify(text, _make_config())
        photo_findings = [f for f in result.findings if f.category == PHICategory.PHOTO]
        assert len(photo_findings) >= 1


class TestEdgeCase11_DEANumber:
    """DEA number → redacted."""

    def test_dea_redacted(self):
        text = "Prescribed by Dr. Smith, DEA# AB1234567."
        result = deidentify(text, _make_config())
        assert "AB1234567" not in result.deidentified_text
        assert "[LICENSE]" in result.deidentified_text


class TestEdgeCase12_AccountNumbers:
    """Account numbers in narrative → redacted."""

    def test_account_ending_redacted(self):
        text = "Copay charged to account ending in 4521, invoice #INV-2024-0891."
        result = deidentify(text, _make_config())
        account_findings = [f for f in result.findings if f.category == PHICategory.ACCOUNT]
        assert len(account_findings) >= 1


class TestEdgeCase14_SafeHarborDates:
    """Safe Harbor mode — dates reduced to year only."""

    def test_dates_to_year(self):
        text = "Patient was admitted on 01/15/2024 and discharged 01/20/2024."
        result = deidentify(text, _make_config("safe_harbor"))
        # Full dates should not be in output
        assert "01/15/2024" not in result.deidentified_text
        assert "01/20/2024" not in result.deidentified_text
        # Year should be present
        assert "2024" in result.deidentified_text


class TestEdgeCase15_SafeHarborAge:
    """Safe Harbor mode — age 90+ redacted."""

    def test_age_92_redacted(self):
        text = "92-year-old male presents with chest pain."
        result = deidentify(text, _make_config("safe_harbor"))
        assert "[AGE_90PLUS]" in result.deidentified_text
        assert "92" not in result.deidentified_text


class TestBatchProcessing:
    def test_batch(self):
        notes = [
            NoteInput(note_id="1", text="Patient John Smith was seen."),
            NoteInput(note_id="2", text="Call 212-555-1234 for follow-up."),
        ]
        results = deidentify_batch(notes, _make_config())
        assert len(results) == 2
        assert results[0].note_id == "1"
        assert results[1].note_id == "2"
        assert "John Smith" not in results[0].deidentified_text


class TestCLI:
    def test_cli_inline(self, capsys):
        """Test CLI with --input flag."""
        import sys
        with patch.object(sys, "argv", [
            "pipeline", "--input", "Patient John Smith was admitted."
        ]):
            main()
        captured = capsys.readouterr()
        assert "John Smith" not in captured.out

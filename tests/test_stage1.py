"""Tests for Stage 1: Rule-based + NER detection."""

import pytest

from src.config import Config, OllamaConfig, ConfidenceThresholds
from src.models import DeidMode, PHICategory
from src.stage1_ner import run_stage1


def _make_config(mode: str = "limited_dataset", provider_phi: bool = True) -> Config:
    """Helper to create a Config for testing."""
    return Config(
        deid_mode=DeidMode(mode),
        mrn_patterns=[r'\b\d{7,10}\b', r'\bMRN[:\s]?\d{6,}\b'],
        provider_names_are_phi=provider_phi,
        confidence_thresholds=ConfidenceThresholds(),
        ollama=OllamaConfig(),
    )


class TestNameDetection:
    def test_basic_name(self):
        text = "Patient John Smith was admitted today."
        findings = run_stage1(text, _make_config())
        name_findings = [f for f in findings if f.category == PHICategory.NAME]
        assert len(name_findings) >= 1
        matched_text = " ".join(f.text for f in name_findings)
        assert "John" in matched_text or "Smith" in matched_text

    def test_name_in_narrative(self):
        text = "Patient's daughter Jennifer flew in from Boston to be at bedside."
        findings = run_stage1(text, _make_config())
        name_findings = [f for f in findings if f.category == PHICategory.NAME]
        assert any("Jennifer" in f.text for f in name_findings)


class TestPhoneDetection:
    def test_phone_standard(self):
        text = "Contact patient at (212) 555-1234 for follow-up."
        findings = run_stage1(text, _make_config())
        phone_findings = [f for f in findings if f.category == PHICategory.PHONE]
        assert len(phone_findings) >= 1

    def test_phone_dashes(self):
        text = "Call 212-555-1234 to schedule."
        findings = run_stage1(text, _make_config())
        phone_findings = [f for f in findings if f.category == PHICategory.PHONE]
        assert len(phone_findings) >= 1


class TestEmailDetection:
    def test_email(self):
        text = "Follow up via john.smith@hospital.org for results."
        findings = run_stage1(text, _make_config())
        email_findings = [f for f in findings if f.category == PHICategory.EMAIL]
        assert len(email_findings) >= 1
        assert any("john.smith@hospital.org" in f.text for f in email_findings)


class TestMRNDetection:
    def test_mrn_with_prefix(self):
        text = "Per records (MRN 1234567), patient has history of diabetes."
        findings = run_stage1(text, _make_config())
        mrn_findings = [f for f in findings if f.category == PHICategory.MRN]
        assert len(mrn_findings) >= 1

    def test_mrn_with_colon(self):
        text = "MRN: 12345678 was reviewed."
        findings = run_stage1(text, _make_config())
        mrn_findings = [f for f in findings if f.category == PHICategory.MRN]
        assert len(mrn_findings) >= 1


class TestSSNDetection:
    def test_ssn(self):
        text = "Patient SSN is 123-45-6789 per intake form."
        findings = run_stage1(text, _make_config())
        ssn_findings = [f for f in findings if f.category == PHICategory.SSN]
        assert len(ssn_findings) >= 1


class TestProviderNameDetection:
    def test_provider_with_dr_prefix(self):
        text = "Discussed with Dr. Sarah Chen, attending cardiologist."
        findings = run_stage1(text, _make_config(provider_phi=True))
        provider_findings = [f for f in findings if f.category in (PHICategory.PROVIDER, PHICategory.NAME)]
        assert len(provider_findings) >= 1

    def test_provider_names_off(self):
        text = "Discussed with Dr. Sarah Chen, attending cardiologist."
        findings = run_stage1(text, _make_config(provider_phi=False))
        provider_findings = [f for f in findings if f.category == PHICategory.PROVIDER]
        assert len(provider_findings) == 0


class TestURLDetection:
    def test_url(self):
        text = "See portal at https://myhealth.hospital.org/patient/12345 for records."
        findings = run_stage1(text, _make_config())
        url_findings = [f for f in findings if f.category == PHICategory.URL]
        assert len(url_findings) >= 1


class TestIPDetection:
    def test_ip_address(self):
        text = "Telehealth session from IP 192.168.1.100 recorded."
        findings = run_stage1(text, _make_config())
        ip_findings = [f for f in findings if f.category == PHICategory.IP]
        assert len(ip_findings) >= 1


class TestDeviceIDDetection:
    def test_device_serial(self):
        text = "Medtronic pacemaker S/N ABC123456 implanted 2023-06-15."
        findings = run_stage1(text, _make_config())
        device_findings = [f for f in findings if f.category == PHICategory.DEVICE_ID]
        assert len(device_findings) >= 1


class TestDEADetection:
    def test_dea_number(self):
        text = "Prescribed by Dr. Smith, DEA# AB1234567."
        findings = run_stage1(text, _make_config())
        license_findings = [f for f in findings if f.category == PHICategory.LICENSE]
        assert len(license_findings) >= 1


class TestPhotoReference:
    def test_photo_keyword(self):
        text = "See attached full-face photo from 2024-01-10 showing facial droop."
        findings = run_stage1(text, _make_config())
        photo_findings = [f for f in findings if f.category == PHICategory.PHOTO]
        assert len(photo_findings) >= 1

    def test_tattoo_reference(self):
        text = "Patient has tattoos on left forearm depicting a dragon."
        findings = run_stage1(text, _make_config())
        photo_findings = [f for f in findings if f.category == PHICategory.PHOTO]
        assert len(photo_findings) >= 1


class TestDateModeFiltering:
    def test_dates_not_flagged_limited_dataset(self):
        text = "Patient was admitted on 01/15/2024 and discharged 01/20/2024."
        findings = run_stage1(text, _make_config(mode="limited_dataset"))
        date_findings = [f for f in findings if f.category == PHICategory.DATE]
        assert len(date_findings) == 0

    def test_dates_flagged_safe_harbor(self):
        text = "Patient was admitted on 01/15/2024 and discharged 01/20/2024."
        findings = run_stage1(text, _make_config(mode="safe_harbor"))
        date_findings = [f for f in findings if f.category == PHICategory.DATE]
        assert len(date_findings) >= 1


class TestSafeHarborAge:
    def test_age_90plus_flagged_safe_harbor(self):
        text = "92-year-old male presents with chest pain."
        findings = run_stage1(text, _make_config(mode="safe_harbor"))
        age_findings = [f for f in findings if f.category == PHICategory.AGE_90PLUS]
        assert len(age_findings) >= 1

    def test_age_below_90_not_flagged_safe_harbor(self):
        text = "85-year-old male presents with chest pain."
        findings = run_stage1(text, _make_config(mode="safe_harbor"))
        age_findings = [f for f in findings if f.category == PHICategory.AGE_90PLUS]
        assert len(age_findings) == 0

    def test_age_not_flagged_limited_dataset(self):
        text = "92-year-old male presents with chest pain."
        findings = run_stage1(text, _make_config(mode="limited_dataset"))
        age_findings = [f for f in findings if f.category == PHICategory.AGE_90PLUS]
        assert len(age_findings) == 0


class TestClinicalContentNotFlagged:
    def test_medications_not_flagged(self):
        text = "Patient on metoprolol 25mg BID, lisinopril 10mg daily."
        findings = run_stage1(text, _make_config())
        # Should not flag medications as PHI (might have some false positives,
        # but the key check is no NAME/SSN/MRN findings for medication text)
        phi_texts = [f.text.lower() for f in findings]
        assert "metoprolol" not in phi_texts
        assert "lisinopril" not in phi_texts

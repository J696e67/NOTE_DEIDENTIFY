"""Stage 1: Rule-based + NER detection using Presidio and spaCy.

This is the workhorse that catches 80-90% of PHI using:
- Standard Presidio recognizers (PERSON, PHONE, EMAIL, URL, IP, SSN, CREDIT_CARD)
- Custom recognizers for medical-specific patterns (MRN, DEA, fax, device IDs, etc.)
- Mode-aware filtering (limited_dataset retains dates/city/state/zip)
"""

import logging
import re
from typing import Optional

from presidio_analyzer import (
    AnalyzerEngine,
    Pattern,
    PatternRecognizer,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider

from src.config import Config
from src.models import DeidMode, PHICategory, PHIFinding

logger = logging.getLogger(__name__)

# Mapping from Presidio entity types to our PHI categories
PRESIDIO_TO_PHI: dict[str, PHICategory] = {
    "PERSON": PHICategory.NAME,
    "PHONE_NUMBER": PHICategory.PHONE,
    "EMAIL_ADDRESS": PHICategory.EMAIL,
    "URL": PHICategory.URL,
    "IP_ADDRESS": PHICategory.IP,
    "US_SSN": PHICategory.SSN,
    "CREDIT_CARD": PHICategory.ACCOUNT,
    "LOCATION": PHICategory.ADDRESS,
    "DATE_TIME": PHICategory.DATE,
    # Custom entity types mapped below
    "MRN": PHICategory.MRN,
    "DEA_NUMBER": PHICategory.LICENSE,
    "FAX_NUMBER": PHICategory.FAX,
    "DEVICE_ID": PHICategory.DEVICE_ID,
    "VEHICLE_ID": PHICategory.VEHICLE_ID,
    "ACCOUNT_NUMBER": PHICategory.ACCOUNT,
    "PROVIDER_NAME": PHICategory.PROVIDER,
    "PHOTO_REFERENCE": PHICategory.PHOTO,
    "BIOMETRIC_REFERENCE": PHICategory.BIOMETRIC,
    "HEALTHPLAN_ID": PHICategory.HEALTHPLAN_ID,
    "OTHER_UNIQUE_ID": PHICategory.OTHER_ID,
}


def _build_mrn_recognizer(mrn_patterns: list[str]) -> PatternRecognizer:
    """Build MRN recognizer from config patterns."""
    patterns = []
    for i, pat in enumerate(mrn_patterns):
        patterns.append(Pattern(name=f"mrn_pattern_{i}", regex=pat, score=0.7))
    return PatternRecognizer(
        supported_entity="MRN",
        patterns=patterns,
        context=["mrn", "medical record", "record number", "chart", "accession"],
    )


def _build_dea_recognizer() -> PatternRecognizer:
    """DEA number: 2 letters + 7 digits (e.g., AB1234567)."""
    return PatternRecognizer(
        supported_entity="DEA_NUMBER",
        patterns=[
            Pattern(
                name="dea_number",
                regex=r'\b[A-Za-z]{2}\d{7}\b',
                score=0.6,
            ),
        ],
        context=["dea", "dea#", "dea number", "prescriber"],
    )


def _build_fax_recognizer() -> PatternRecognizer:
    """Fax numbers: phone-like patterns near fax keywords."""
    return PatternRecognizer(
        supported_entity="FAX_NUMBER",
        patterns=[
            Pattern(
                name="fax_with_keyword",
                regex=r'(?i)(?:fax|facsimile|f:)\s*[#:]?\s*[\(]?\d{3}[\)]?[-.\s]?\d{3}[-.\s]?\d{4}',
                score=0.85,
            ),
        ],
    )


def _build_device_id_recognizer() -> PatternRecognizer:
    """Device serial numbers near keywords like S/N, serial, pacemaker, implant."""
    return PatternRecognizer(
        supported_entity="DEVICE_ID",
        patterns=[
            Pattern(
                name="serial_number",
                regex=r'(?i)(?:S/N|serial(?:\s*(?:number|no|#))?|SN)[:\s]+[A-Za-z0-9\-]{5,20}',
                score=0.8,
            ),
        ],
        context=["device", "pacemaker", "implant", "prosthetic", "defibrillator", "serial", "medtronic", "stryker", "boston scientific"],
    )


def _build_vehicle_id_recognizer() -> PatternRecognizer:
    """VIN: 17 alphanumeric (no I, O, Q)."""
    return PatternRecognizer(
        supported_entity="VEHICLE_ID",
        patterns=[
            Pattern(
                name="vin",
                regex=r'\b[A-HJ-NPR-Z0-9]{17}\b',
                score=0.5,
            ),
        ],
        context=["vin", "vehicle", "license plate", "plate number", "registration"],
    )


def _build_account_number_recognizer() -> PatternRecognizer:
    """Account numbers near keywords like account, invoice, acct#, visit#."""
    return PatternRecognizer(
        supported_entity="ACCOUNT_NUMBER",
        patterns=[
            Pattern(
                name="account_keyword_number",
                regex=r'(?i)(?:account|acct|invoice|visit|accession)\s*(?:#|number|no\.?)?\s*:?\s*[A-Za-z0-9\-]{3,20}',
                score=0.7,
            ),
            Pattern(
                name="invoice_pattern",
                regex=r'(?i)#?INV[-\s]?\d{4}[-\s]?\d{3,6}',
                score=0.8,
            ),
            Pattern(
                name="account_ending_in",
                regex=r'(?i)(?:account|card)\s+(?:ending\s+in|#)\s*\d{3,6}',
                score=0.85,
            ),
        ],
    )


def _build_ssn_recognizer() -> PatternRecognizer:
    """SSN pattern recognizer to complement Presidio's built-in US_SSN."""
    return PatternRecognizer(
        supported_entity="US_SSN",
        patterns=[
            Pattern(
                name="ssn_dashes",
                regex=r'\b\d{3}-\d{2}-\d{4}\b',
                score=0.7,
            ),
            Pattern(
                name="ssn_no_dashes",
                regex=r'\b\d{9}\b',
                score=0.3,
            ),
        ],
        context=["ssn", "social security", "social security number", "ss#"],
    )


def _build_provider_name_recognizer() -> PatternRecognizer:
    """Provider names: name patterns after Dr., MD, DO, NP, PA-C, RN, APRN."""
    return PatternRecognizer(
        supported_entity="PROVIDER_NAME",
        patterns=[
            Pattern(
                name="dr_prefix",
                regex=r'(?i)\bDr\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*',
                score=0.85,
            ),
            Pattern(
                name="credential_suffix",
                regex=r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*,?\s*(?:MD|DO|NP|PA-C|PA|RN|APRN|DPM|DDS|DMD)\b',
                score=0.7,
            ),
        ],
    )


def _build_photo_reference_recognizer() -> PatternRecognizer:
    """Photo/image references: keywords like photo, image, tattoo, full-face."""
    return PatternRecognizer(
        supported_entity="PHOTO_REFERENCE",
        patterns=[
            Pattern(
                name="photo_keyword",
                regex=r'(?i)\b(?:full[- ]?face\s+(?:photo(?:graph)?|image|picture)|(?:attached|see)\s+(?:photo(?:graph)?|image|picture)|facial\s+(?:photo(?:graph)?|image)|(?:photo(?:graph)?|image)\s+(?:of|showing)\s+(?:patient|face))',
                score=0.85,
            ),
            Pattern(
                name="tattoo_reference",
                regex=r'(?i)\btattoo(?:s)?\s+(?:on|of|depicting|reading|showing)',
                score=0.7,
            ),
        ],
    )


def _build_biometric_recognizer() -> PatternRecognizer:
    """Biometric identifiers: fingerprints, voiceprints, retinal scan."""
    return PatternRecognizer(
        supported_entity="BIOMETRIC_REFERENCE",
        patterns=[
            Pattern(
                name="biometric_keyword",
                regex=r'(?i)\b(?:fingerprint|voiceprint|retinal\s+scan|iris\s+scan|biometric)\b',
                score=0.8,
            ),
        ],
    )


def _build_healthplan_id_recognizer() -> PatternRecognizer:
    """Health plan beneficiary numbers / insurance member IDs."""
    return PatternRecognizer(
        supported_entity="HEALTHPLAN_ID",
        patterns=[
            Pattern(
                name="insurance_id",
                regex=r'(?i)(?:member|subscriber|beneficiary|insurance|policy)\s*(?:ID|#|number|no\.?)\s*:?\s*[A-Za-z0-9\-]{5,20}',
                score=0.75,
            ),
        ],
    )


def _build_other_id_recognizer() -> PatternRecognizer:
    """Catch-all for unique IDs: Healthix IDs, internal system IDs, etc."""
    return PatternRecognizer(
        supported_entity="OTHER_UNIQUE_ID",
        patterns=[
            Pattern(
                name="healthix_id",
                regex=r'(?i)Healthix\s*(?:ID)?\s*[A-Za-z]?-?\d{3,10}',
                score=0.8,
            ),
            Pattern(
                name="generic_system_id",
                regex=r'(?i)(?:patient|subject|case|study)\s*(?:ID|#)\s*:?\s*[A-Za-z0-9\-]{3,15}',
                score=0.5,
            ),
        ],
        context=["id", "identifier", "system", "healthix"],
    )


# Singleton analyzer engine (heavy to initialize)
_analyzer_engine: Optional[AnalyzerEngine] = None
_analyzer_config_hash: Optional[int] = None


def _get_analyzer(config: Config) -> AnalyzerEngine:
    """Get or create Presidio AnalyzerEngine with custom recognizers."""
    global _analyzer_engine, _analyzer_config_hash

    # Simple cache: rebuild if config changes
    config_hash = hash((
        tuple(config.mrn_patterns),
        config.provider_names_are_phi,
        config.deid_mode,
    ))
    if _analyzer_engine is not None and _analyzer_config_hash == config_hash:
        return _analyzer_engine

    # Create NLP engine with spaCy
    nlp_config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }
    nlp_engine = NlpEngineProvider(nlp_configuration=nlp_config).create_engine()

    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

    # Add custom recognizers
    analyzer.registry.add_recognizer(_build_mrn_recognizer(config.mrn_patterns))
    analyzer.registry.add_recognizer(_build_dea_recognizer())
    analyzer.registry.add_recognizer(_build_fax_recognizer())
    analyzer.registry.add_recognizer(_build_device_id_recognizer())
    analyzer.registry.add_recognizer(_build_vehicle_id_recognizer())
    analyzer.registry.add_recognizer(_build_account_number_recognizer())
    analyzer.registry.add_recognizer(_build_photo_reference_recognizer())
    analyzer.registry.add_recognizer(_build_biometric_recognizer())
    analyzer.registry.add_recognizer(_build_healthplan_id_recognizer())
    analyzer.registry.add_recognizer(_build_other_id_recognizer())
    analyzer.registry.add_recognizer(_build_ssn_recognizer())

    if config.provider_names_are_phi:
        analyzer.registry.add_recognizer(_build_provider_name_recognizer())

    _analyzer_engine = analyzer
    _analyzer_config_hash = config_hash
    return analyzer


def _presidio_result_to_finding(
    result: RecognizerResult, text: str
) -> Optional[PHIFinding]:
    """Convert a Presidio RecognizerResult to our PHIFinding model."""
    category = PRESIDIO_TO_PHI.get(result.entity_type)
    if category is None:
        logger.warning(f"Unknown Presidio entity type: {result.entity_type}")
        return None

    return PHIFinding(
        text=text[result.start:result.end],
        start=result.start,
        end=result.end,
        category=category,
        confidence=result.score,
        reasoning=f"Detected by Presidio as {result.entity_type}",
        stage="ner",
    )


def _filter_by_mode(
    findings: list[PHIFinding], mode: DeidMode
) -> list[PHIFinding]:
    """Filter findings based on de-identification mode.

    In limited_dataset mode: drop DATE and geographic data (city/state/zip).
    In safe_harbor mode: keep everything (dates, ages 90+, all geographic data).
    """
    if mode == DeidMode.SAFE_HARBOR:
        # Keep everything in safe harbor mode
        return findings

    # Limited dataset: retain dates and some geographic data
    filtered = []
    for f in findings:
        # Drop date findings in limited_dataset mode
        if f.category == PHICategory.DATE:
            continue
        # Note: We keep ADDRESS findings because in limited_dataset mode,
        # only street addresses are removed (city/state/zip are retained).
        # The distinction between street address vs city/state/zip
        # is handled at the post-processing stage.
        filtered.append(f)
    return filtered


def _detect_safe_harbor_ages(text: str) -> list[PHIFinding]:
    """Detect ages >= 90 for Safe Harbor mode redaction."""
    findings = []
    # Match patterns like "92-year-old", "age 95", "aged 91"
    age_patterns = [
        (r'\b(9[0-9]|[1-9]\d{2,})\s*[-–]?\s*(?:year|yr|y/?o)s?\s*[-–]?\s*old\b', 'age-year-old'),
        (r'(?i)\bage[d]?\s+(9[0-9]|[1-9]\d{2,})\b', 'age-keyword'),
    ]
    for pattern, name in age_patterns:
        for m in re.finditer(pattern, text):
            age_val = int(m.group(1))
            if age_val >= 90:
                findings.append(PHIFinding(
                    text=m.group(0),
                    start=m.start(),
                    end=m.end(),
                    category=PHICategory.AGE_90PLUS,
                    confidence=0.95,
                    reasoning=f"Age {age_val} >= 90, must be redacted in Safe Harbor mode",
                    stage="ner",
                ))
    return findings


def run_stage1(text: str, config: Config) -> list[PHIFinding]:
    """Run Stage 1 NER-based PHI detection.

    Args:
        text: Raw clinical note text.
        config: Pipeline configuration.

    Returns:
        List of PHI findings from rule-based + NER detection.
    """
    analyzer = _get_analyzer(config)

    # Define which Presidio entities to look for
    entities = [
        "PERSON",
        "PHONE_NUMBER",
        "EMAIL_ADDRESS",
        "URL",
        "IP_ADDRESS",
        "US_SSN",
        "CREDIT_CARD",
        "LOCATION",
        "DATE_TIME",
        # Custom entities
        "MRN",
        "DEA_NUMBER",
        "FAX_NUMBER",
        "DEVICE_ID",
        "VEHICLE_ID",
        "ACCOUNT_NUMBER",
        "PHOTO_REFERENCE",
        "BIOMETRIC_REFERENCE",
        "HEALTHPLAN_ID",
        "OTHER_UNIQUE_ID",
    ]
    if config.provider_names_are_phi:
        entities.append("PROVIDER_NAME")

    # Run Presidio analysis
    results = analyzer.analyze(
        text=text,
        entities=entities,
        language="en",
        score_threshold=0.3,  # Low threshold — recall over precision
    )

    # Convert to our model
    findings = []
    for result in results:
        finding = _presidio_result_to_finding(result, text)
        if finding is not None:
            findings.append(finding)

    # Add Safe Harbor-specific detections
    if config.deid_mode == DeidMode.SAFE_HARBOR:
        findings.extend(_detect_safe_harbor_ages(text))

    # Filter by mode
    findings = _filter_by_mode(findings, config.deid_mode)

    return findings

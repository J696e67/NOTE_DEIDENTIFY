"""Stage 3: Post-processing — merge, deduplicate, apply replacements.

Combines Stage 1 + Stage 2 findings, resolves overlaps, applies replacements,
and handles Safe Harbor-specific transformations (date→year, age 90+).
"""

import logging
import re
from datetime import datetime

from src.config import Config
from src.models import DeidMode, DeidResult, PHICategory, PHIFinding
from src.utils import merge_overlapping_spans

logger = logging.getLogger(__name__)

# Regex for final safety-net consistency check
SAFETY_NET_PATTERNS = [
    # SSN
    (r'\b\d{3}-\d{2}-\d{4}\b', PHICategory.SSN, "Possible SSN pattern in final text"),
    # Email
    (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', PHICategory.EMAIL, "Possible email in final text"),
    # Phone (US)
    (r'(?<!\d)(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})(?!\d)', PHICategory.PHONE, "Possible phone in final text"),
]


def _get_replacement(finding: PHIFinding, mode: DeidMode) -> str:
    """Get the replacement string for a finding.

    In Safe Harbor mode:
    - DATE findings → year extracted from text, or [DATE] if no year found
    - AGE_90PLUS findings → [AGE_90PLUS] (but handled via regex, not here)

    In all modes:
    - Other categories → [CATEGORY] tag
    """
    if mode == DeidMode.SAFE_HARBOR and finding.category == PHICategory.DATE:
        # Extract year from the date text
        year_match = re.search(r'((?:19|20)\d{2})', finding.text)
        if year_match:
            return year_match.group(1)
        return "[DATE]"

    return f"[{finding.category.value}]"


def _apply_all_replacements(text: str, findings: list[PHIFinding], mode: DeidMode) -> str:
    """Apply all replacements in a single pass (reverse order to preserve offsets)."""
    sorted_findings = sorted(findings, key=lambda f: f.start, reverse=True)
    result = text
    for finding in sorted_findings:
        replacement = _get_replacement(finding, mode)
        result = result[:finding.start] + replacement + result[finding.end:]
    return result


def _safe_harbor_transform_ages(text: str) -> str:
    """In Safe Harbor mode, replace ages >= 90 with [AGE_90PLUS].

    Handles patterns like "92-year-old", "age 95".
    Applied after tag replacements since it's regex-based on the output text.
    """
    def replace_age(m):
        age_val = int(m.group(1))
        if age_val >= 90:
            return m.group(0).replace(m.group(1), "[AGE_90PLUS]")
        return m.group(0)

    patterns = [
        r'\b(9[0-9]|[1-9]\d{2,})\s*[-–]?\s*(?:year|yr|y/?o)s?\s*[-–]?\s*old\b',
        r'(?i)\bage[d]?\s+(9[0-9]|[1-9]\d{2,})\b',
    ]
    result = text
    for pattern in patterns:
        result = re.sub(pattern, replace_age, result)
    return result


def _run_consistency_check(text: str) -> list[PHIFinding]:
    """Final safety net: scan de-identified text for obvious PHI patterns that were missed."""
    new_findings = []

    # Find positions of existing replacement tags [TAG] to skip them
    tag_positions = set()
    for m in re.finditer(r'\[[A-Z_]+\]', text):
        for i in range(m.start(), m.end()):
            tag_positions.add(i)

    for pattern, category, reasoning in SAFETY_NET_PATTERNS:
        for m in re.finditer(pattern, text):
            if any(i in tag_positions for i in range(m.start(), m.end())):
                continue

            new_findings.append(PHIFinding(
                text=m.group(0),
                start=m.start(),
                end=m.end(),
                category=category,
                confidence=0.6,
                reasoning=reasoning,
                stage="postprocess",
            ))

    return new_findings


def run_postprocess(
    text: str,
    findings: list[PHIFinding],
    config: Config,
) -> DeidResult:
    """Run Stage 3 post-processing.

    1. Merge & deduplicate findings from Stage 1 + Stage 2
    2. Apply ALL replacements in a single pass (preserving offsets)
    3. Safe Harbor age transformation (regex-based, after replacements)
    4. Consistency check on final text
    5. Return DeidResult with full audit record

    Args:
        text: Original clinical note text.
        findings: Combined findings from Stage 1 and Stage 2.
        config: Pipeline configuration.

    Returns:
        DeidResult with de-identified text and all findings.
    """
    # Step 1: Merge & deduplicate
    merged = merge_overlapping_spans(findings)

    # Step 2: Determine which findings to replace
    # In safe harbor: replace all (dates → year, AGE_90PLUS handled separately, rest → [TAG])
    # In limited_dataset: dates already filtered in stage1, so just replace remaining
    to_replace = [f for f in merged if f.category != PHICategory.AGE_90PLUS]

    # Step 3: Apply all replacements in a single pass
    result_text = _apply_all_replacements(text, to_replace, config.deid_mode)

    # Step 4: Safe Harbor age transformation (regex-based on result text)
    if config.deid_mode == DeidMode.SAFE_HARBOR:
        result_text = _safe_harbor_transform_ages(result_text)

    # Step 5: Consistency check
    safety_findings = _run_consistency_check(result_text)
    if safety_findings:
        logger.info(
            "Consistency check found %d additional potential PHI items",
            len(safety_findings),
        )
        result_text = _apply_all_replacements(result_text, safety_findings, config.deid_mode)
        merged.extend(safety_findings)

    # Step 6: Build audit result
    return DeidResult(
        original_text=text,
        deidentified_text=result_text,
        findings=merged,
        mode=config.deid_mode,
        timestamp=datetime.now(),
    )

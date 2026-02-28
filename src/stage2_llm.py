"""Stage 2: LLM refinement using Ollama (local).

Catches what NER missed: names in narrative context, ambiguous identifiers, etc.
All processing stays on-premises via Ollama — no data leaves the network.
"""

import json
import logging
from typing import Optional

import requests

from src.config import Config
from src.models import DeidMode, PHICategory, PHIFinding

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = """You are a clinical text de-identification system operating under Mount Sinai HIPAA Compliance policy.

CURRENT MODE: {deid_mode}  (either "safe_harbor" or "limited_dataset")

TASK: Review the following clinical note that has already been partially de-identified by an NER system. Identify ANY remaining instances of the 18 HIPAA identifiers that were missed.

The 18 identifiers are:
1. Names (patient, relatives, employers, household members)
2. Geographic data smaller than state (street, city, county, zip, geocodes)
3. Dates except year (DOB, admission, discharge, service, death)
4. Telephone numbers
5. Fax numbers
6. Email addresses
7. Social Security numbers
8. Medical record numbers
9. Health plan beneficiary numbers
10. Account numbers (health plan, credit card, bank, invoice, visit, accession)
11. Certificate/license numbers (DEA, medical license, driver's license)
12. Vehicle identifiers and serial numbers (VINs, plates)
13. Device identifiers and serial numbers (pacemakers, implants)
14. Web URLs
15. IP addresses
16. Biometric identifiers (fingerprints, voiceprints)
17. Full-face photographs and comparable images (tattoos, unique physical characteristics)
18. Any other unique identifying number, characteristic, or code

IF MODE IS "limited_dataset", RETAIN the following (do NOT flag these):
- All dates (birth, admission, discharge, service dates)
- City, state, zip code
- Patient age (any age, including 89+)

IF MODE IS "safe_harbor", ALSO flag:
- All date elements except year
- All geographic data smaller than state (keep only first 3 zip digits if population >20k)
- Ages 90 and over

ALWAYS RETAIN (never flag in any mode):
- All clinical content (diagnoses, medications, labs, vitals, procedures)

For each PHI instance found, return JSON:
{{
  "findings": [
    {{
      "text": "exact text span",
      "start": character_offset_start,
      "end": character_offset_end,
      "category": "NAME|ADDRESS|DATE|PHONE|FAX|EMAIL|SSN|MRN|HEALTHPLAN_ID|ACCOUNT|LICENSE|VEHICLE_ID|DEVICE_ID|URL|IP|BIOMETRIC|PHOTO|OTHER_ID",
      "confidence": 0.0-1.0,
      "reasoning": "brief explanation"
    }}
  ]
}}

If no additional PHI is found, return: {{"findings": []}}

IMPORTANT:
- Err on the side of OVER-detection. Flag uncertain items with lower confidence.
- "Patient's son works at Google in Mountain View" — "son" is not PHI, but if a name is mentioned, flag it.
- Provider names: flag as NAME with sub-category PROVIDER (configurable whether to redact).
- Common clinical abbreviations (BID, PRN, NPO) are NOT PHI.
- References to photos, tattoos, or unique physical characteristics → flag as PHOTO (#17).
- Any unique ID not covered by categories 1-17 → flag as OTHER_ID (#18).
"""

# Valid PHI category names for validation
VALID_CATEGORIES = {c.value for c in PHICategory}


def build_system_prompt(config: Config) -> str:
    """Build the system prompt with the current deid_mode injected."""
    return SYSTEM_PROMPT_TEMPLATE.format(deid_mode=config.deid_mode.value)


def build_user_prompt(text: str, stage1_findings: list[PHIFinding]) -> str:
    """Build the user prompt including the note text and Stage 1 findings summary."""
    parts = [
        "CLINICAL NOTE TO REVIEW:\n",
        text,
        "\n\n",
    ]

    if stage1_findings:
        parts.append("ALREADY DETECTED BY NER (Stage 1):\n")
        for f in stage1_findings:
            parts.append(
                f"- [{f.category.value}] \"{f.text}\" "
                f"(chars {f.start}-{f.end}, confidence {f.confidence:.2f})\n"
            )
        parts.append(
            "\nPlease identify any ADDITIONAL PHI that was MISSED by the NER system above. "
            "Do not re-report items already detected.\n"
        )
    else:
        parts.append(
            "\nNo PHI was detected by the NER system. "
            "Please identify ALL PHI instances in the note above.\n"
        )

    return "".join(parts)


def _call_ollama(
    system_prompt: str,
    user_prompt: str,
    config: Config,
) -> Optional[str]:
    """Call the Ollama API and return the raw response content.

    Returns None if Ollama is unreachable or returns an error.
    """
    try:
        response = requests.post(
            f"{config.ollama.base_url}/api/chat",
            json={
                "model": config.ollama.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": config.ollama.temperature,
                    "num_ctx": config.ollama.num_ctx,
                },
            },
            timeout=config.ollama.timeout,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        logger.warning(
            "Ollama is not reachable at %s. Skipping LLM refinement.",
            config.ollama.base_url,
        )
        return None
    except requests.exceptions.Timeout:
        logger.warning("Ollama request timed out. Skipping LLM refinement.")
        return None
    except (requests.exceptions.RequestException, KeyError) as e:
        logger.warning("Ollama API error: %s. Skipping LLM refinement.", e)
        return None


def _parse_response(raw_content: str, text: str) -> list[PHIFinding]:
    """Parse the LLM JSON response into PHIFinding objects.

    Handles malformed responses gracefully.
    """
    try:
        data = json.loads(raw_content)
    except json.JSONDecodeError:
        logger.warning("LLM returned invalid JSON: %s", raw_content[:200])
        return []

    if not isinstance(data, dict) or "findings" not in data:
        logger.warning("LLM response missing 'findings' key: %s", raw_content[:200])
        return []

    findings = []
    for item in data["findings"]:
        try:
            # Validate category
            category_str = item.get("category", "")
            if category_str not in VALID_CATEGORIES:
                logger.warning("Invalid PHI category from LLM: %s", category_str)
                continue

            # Validate offsets
            start = int(item.get("start", -1))
            end = int(item.get("end", -1))
            found_text = item.get("text", "")

            # If offsets are invalid, try to find the text in the original
            if start < 0 or end < 0 or start >= end or end > len(text):
                idx = text.find(found_text)
                if idx >= 0:
                    start = idx
                    end = idx + len(found_text)
                else:
                    logger.warning(
                        "LLM finding has invalid offsets and text not found: %s",
                        found_text,
                    )
                    continue

            # Verify text matches
            actual_text = text[start:end]
            if actual_text != found_text and found_text:
                # Try to find the text near the reported position
                idx = text.find(found_text)
                if idx >= 0:
                    start = idx
                    end = idx + len(found_text)

            confidence = float(item.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))

            findings.append(PHIFinding(
                text=text[start:end],
                start=start,
                end=end,
                category=PHICategory(category_str),
                confidence=confidence,
                reasoning=item.get("reasoning", "Detected by LLM"),
                stage="llm",
            ))
        except (ValueError, TypeError, KeyError) as e:
            logger.warning("Error parsing LLM finding: %s — %s", item, e)
            continue

    return findings


def run_stage2(
    text: str,
    stage1_findings: list[PHIFinding],
    config: Config,
) -> list[PHIFinding]:
    """Run Stage 2 LLM-based PHI detection refinement.

    Args:
        text: Original clinical note text.
        stage1_findings: Findings from Stage 1 (NER).
        config: Pipeline configuration.

    Returns:
        List of additional PHI findings from LLM analysis.
        Returns empty list if Ollama is unreachable.
    """
    system_prompt = build_system_prompt(config)
    user_prompt = build_user_prompt(text, stage1_findings)

    # First attempt
    raw_content = _call_ollama(system_prompt, user_prompt, config)
    if raw_content is None:
        return []

    findings = _parse_response(raw_content, text)

    # If parsing failed (empty findings from non-empty response), retry once
    if not findings and raw_content.strip() not in ('{"findings": []}', '{"findings":[]}'):
        logger.info("LLM response parsing yielded no findings, retrying once.")
        raw_content = _call_ollama(system_prompt, user_prompt, config)
        if raw_content is not None:
            findings = _parse_response(raw_content, text)

    return findings

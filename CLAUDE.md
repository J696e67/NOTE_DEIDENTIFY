# CLAUDE.md — Clinical Notes De-identification Pipeline

## Project Overview

Build a **configurable de-identification pipeline** for clinical free-text notes supporting both **HIPAA Safe Harbor** (18 identifiers) and **Limited Dataset** (16 identifiers) modes. The system removes PHI from unstructured clinical text (progress notes, H&P, discharge summaries, etc.) per Mount Sinai HIPAA Compliance policy.

In **Limited Dataset mode** (default), notes can be shared with researchers under a Data Use Agreement (DUA) per HIPAA §164.514(e) — dates, city/state/zip, and ages are **retained** for research utility.

In **Safe Harbor mode**, all 18 identifiers are removed, including dates (reduced to year), geographic data (first 3 zip digits only), and ages 90+.

**Key advantage: All LLM processing runs locally via Ollama.** No clinical text ever leaves the institutional network — eliminating data exfiltration risk and simplifying IRB/compliance review.

## Architecture

```
JIRA Ticket (researcher request)
        │
        ▼
┌─────────────────────────────────┐
│     Request Intake Module       │  ← Parse ticket: study ID, cohort criteria, note types
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│     Note Extraction (SQL/EHR)   │  ← Pull raw notes from clinical data warehouse
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│   De-identification Pipeline    │
│                                 │
│  Stage 1: Rule-based + NER      │  ← spaCy / Presidio — fast first pass
│  Stage 2: LLM refinement        │  ← Ollama (local) — context-aware detection
│  Stage 3: Post-processing       │  ← Consistency checks, tag normalization
│                                 │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│     QA / Human Review Queue     │  ← Low-confidence items flagged for informaticist
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│     Audit Trail + Data Release  │  ← Log everything; deliver via secure channel
└─────────────────────────────────┘
```

## Tech Stack

- **Language**: Python 3.11+
- **NER / Rule-based**: spaCy (en_core_web_trf), Microsoft Presidio
- **LLM**: Ollama (local) — use llama3.1:8b for dev, llama3.1:70b or medllama2 for production
- **Data**: pandas for tabular, note text as plain strings
- **Queue/Review UI**: Streamlit (MVP) or integrate into existing JIRA workflow
- **Storage**: Output as CSV/parquet with original note ID + de-identified text
- **Testing**: pytest, with annotated gold-standard notes for evaluation

## PHI Categories to Remove (18 HIPAA Identifiers per Mount Sinai Policy)

Per Mount Sinai HIPAA Compliance (icahn.mssm.edu), ALL of the following identifiers must be removed for patient-related information to no longer be considered PHI:

| # | Category | Replacement Tag | Mount Sinai Notes |
|---|----------|----------------|-------------------|
| 1 | Names | `[NAME]` | Patient, relatives, employers, household members |
| 2 | Geographic data smaller than state | `[ADDRESS]` | Street address, city, county, precinct, zip code, geocodes. **Limited Dataset retains city/state/zip** |
| 3 | All elements of dates (except year) | `[DATE]` | DOB, date of service, admission, discharge, death. **Limited Dataset retains all dates** |
| 4 | Telephone numbers | `[PHONE]` | All formats, including metadata in EHR systems |
| 5 | Fax numbers | `[FAX]` | Still widely used at Mount Sinai for patient info exchange |
| 6 | Email addresses | `[EMAIL]` | Including mountsinai.org addresses in notes |
| 7 | Social Security numbers | `[SSN]` | Highest sensitivity — can lead to identity theft/fraud |
| 8 | Medical record numbers | `[MRN]` | Institution-specific format; also catch accession numbers |
| 9 | Health plan beneficiary numbers | `[HEALTHPLAN_ID]` | Insurance member IDs |
| 10 | Account numbers | `[ACCOUNT]` | Health plan, credit card, bank, invoice, visit, or accession numbers |
| 11 | Certificate/license numbers | `[LICENSE]` | DEA numbers, medical license numbers, driver's license |
| 12 | Vehicle identifiers & serial numbers | `[VEHICLE_ID]` | VINs, license plates — rare in clinical notes |
| 13 | Device identifiers & serial numbers | `[DEVICE_ID]` | Pacemaker, implant, prosthetic serial numbers |
| 14 | Web URLs | `[URL]` | Patient portal links, MyChart URLs with patient IDs |
| 15 | IP addresses | `[IP]` | Telehealth session metadata |
| 16 | Biometric identifiers | `[BIOMETRIC]` | Fingerprints, voiceprints, dental x-ray patterns |
| 17 | Full-face photographs & comparable images | `[PHOTO]` | Full face, dental x-rays, unique physical characteristics (tattoos, clothes, abnormalities) |
| 18 | Any other unique identifying number, characteristic, or code | `[OTHER_ID]` | Catch-all — any identifier not listed above that could identify the patient. Does NOT include codes assigned by investigator for research |

### Mode: Safe Harbor vs Limited Dataset (Configurable)

The pipeline supports **two modes** controlled by `config.yaml`:

**Safe Harbor mode** (`mode: safe_harbor`): Remove ALL 18 identifiers. Dates reduced to year only. Ages 90+ replaced with `[AGE_90PLUS]`. Geographic data reduced to first 3 digits of zip (if population >20k).

**Limited Dataset mode** (`mode: limited_dataset`): Remove 16 direct identifiers. The following are **RETAINED** for research utility:
- **Dates**: admission, discharge, service, birth, death — ALL kept as-is
- **City, State, Zip code**: kept as-is (only street address removed)
- **Ages**: ALL ages kept, including 89+ (Safe Harbor would require 90+ → `[AGE_90PLUS]`)

```yaml
# config.yaml
deid_mode: "limited_dataset"   # Options: "safe_harbor" | "limited_dataset"
```

## De-identification Pipeline Details

### Stage 1: Rule-based + NER (Presidio / spaCy)

```python
# Use Presidio with custom recognizers for medical-specific patterns
# Priority: high recall > high precision (over-detection preferred)

# Custom recognizers needed for Mount Sinai's 18 PHI categories:
# - MRN patterns (Mount Sinai-specific format, also accession numbers)
# - Provider name patterns (Dr. / MD / DO / NP / PA / RN + name)
# - DEA numbers (format: 2 letters + 7 digits, e.g. AB1234567)
# - Device serial numbers (pacemaker, implant — format varies by manufacturer)
# - Relative/employer names embedded in narrative ("patient's daughter Jennifer")
# - Account numbers (health plan, credit card, bank, invoice, visit numbers)
# - Photo/image references ("see attached photo", "full-face image", tattoo descriptions)
# - Vehicle identifiers (VIN format: 17 alphanumeric characters)
# - Catch-all unique IDs (#18): Healthix IDs, internal system IDs, research subject codes
```

**Configuration**: MRN regex pattern is institution-specific. Store in `config.yaml`:

```yaml
# De-identification mode
deid_mode: "limited_dataset"    # Options: "safe_harbor" | "limited_dataset"

mrn_patterns:
  - '\b\d{7,10}\b'           # Generic 7-10 digit
  - '\bMRN[:\s]?\d{6,}\b'    # Prefixed
  # Add institution-specific pattern here

provider_names_are_phi: true   # Toggle per IRB requirement — Mount Sinai treats as configurable

ollama:
  base_url: "http://localhost:11434"
  model: "llama3.1:8b"          # Switch to llama3.1:70b or medllama2 for production
  temperature: 0.0
  num_ctx: 8192                 # Increase for longer notes (max depends on model)
  timeout: 120                  # Seconds; larger models need more time
```

### Stage 2: LLM Refinement (Ollama — Local)

The LLM pass catches what rule-based misses: names embedded in narrative, contextual identifiers, ambiguous references. All processing stays on-premises — no data leaves the network.

**System prompt for Ollama API call:**

```
You are a clinical text de-identification system operating under Mount Sinai HIPAA Compliance policy.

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
{
  "findings": [
    {
      "text": "exact text span",
      "start": character_offset_start,
      "end": character_offset_end,
      "category": "NAME|ADDRESS|DATE|PHONE|FAX|EMAIL|SSN|MRN|HEALTHPLAN_ID|ACCOUNT|LICENSE|VEHICLE_ID|DEVICE_ID|URL|IP|BIOMETRIC|PHOTO|OTHER_ID",
      "confidence": 0.0-1.0,
      "reasoning": "brief explanation"
    }
  ]
}

If no additional PHI is found, return: {"findings": []}

IMPORTANT:
- Err on the side of OVER-detection. Flag uncertain items with lower confidence.
- "Patient's son works at Google in Mountain View" — "son" is not PHI, but if a name is mentioned, flag it.
- Provider names: flag as NAME with sub-category PROVIDER (configurable whether to redact).
- Common clinical abbreviations (BID, PRN, NPO) are NOT PHI.
- References to photos, tattoos, or unique physical characteristics → flag as PHOTO (#17).
- Any unique ID not covered by categories 1-17 → flag as OTHER_ID (#18).
```

**Ollama API call pattern:**

```python
import requests

def llm_refine(note_text: str, system_prompt: str, model: str = "llama3.1:8b") -> dict:
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": note_text}
            ],
            "format": "json",   # Force JSON output
            "stream": False,
            "options": {
                "temperature": 0.0,       # Deterministic for consistency
                "num_ctx": 8192           # Adjust based on note length
            }
        }
    )
    return response.json()["message"]["content"]
```

**Model selection guidance:**
- `llama3.1:8b` — fast, good for dev/testing, fits on MacBook Air
- `llama3.1:70b` — production quality, needs GPU server (48GB+ VRAM)
- `medllama2` or `meditron` — medical-domain fine-tuned, better clinical entity understanding
- Run `ollama list` to see available models; `ollama pull <model>` to download

### Stage 3: Post-processing

- Merge Stage 1 + Stage 2 findings; deduplicate overlapping spans
- Apply replacements: longest match wins for overlapping detections
- Normalize tags: ensure consistent format `[CATEGORY]`
- **Confidence scoring**: Each replacement gets a confidence score
  - ≥ 0.9 → auto-redact
  - 0.7 - 0.9 → auto-redact but flag for QA sample review
  - < 0.7 → route to human review queue

## QA / Human Review

- Low-confidence items presented to informaticist in a simple review UI
- Reviewer sees: original text span (highlighted), surrounding context (±50 chars), suggested category, confidence score
- Reviewer action: approve redaction / reject (keep original) / re-categorize
- All decisions logged with reviewer ID and timestamp → audit trail

**Target**: ≤5% of detections should need human review after pipeline is tuned.

## Evaluation

### Gold Standard

Create an annotated test set of ~200 notes with manually labeled PHI spans. Use this for:

- **Recall** (most critical metric): % of true PHI instances caught. Target: ≥ 98%
- **Precision**: % of flagged items that are actually PHI. Target: ≥ 90%
- **F1**: Harmonic mean. Target: ≥ 94%

Recall matters more than precision — a missed PHI is a compliance risk; a false positive just means a word gets unnecessarily redacted.

### Evaluation script

```bash
python evaluate.py --gold data/gold_standard.jsonl --predicted output/predictions.jsonl
# Outputs: recall, precision, F1 by category + overall
# Also outputs: list of false negatives for error analysis
```

## File Structure

```
clinical-deid/
├── CLAUDE.md                  # This file
├── config.yaml                # Institution-specific settings (MRN patterns, flags)
├── pyproject.toml
├── src/
│   ├── __init__.py
│   ├── pipeline.py            # Main orchestrator: run full pipeline on a note
│   ├── stage1_ner.py          # Presidio + spaCy + custom recognizers
│   ├── stage2_llm.py          # Ollama local LLM refinement pass
│   ├── stage3_postprocess.py  # Merge, deduplicate, apply replacements
│   ├── models.py              # Pydantic models: PHIFinding, DeidResult, etc.
│   ├── config.py              # Load and validate config.yaml
│   └── utils.py               # Text span operations, offset math
├── review/
│   ├── app.py                 # Streamlit QA review interface
│   └── templates/
├── evaluation/
│   ├── evaluate.py            # Scoring script
│   └── data/
│       └── gold_standard.jsonl
├── scripts/
│   ├── batch_process.py       # Process notes in bulk from CSV/DB
│   └── export_results.py      # Export de-identified notes for delivery
└── tests/
    ├── test_stage1.py
    ├── test_stage2.py
    ├── test_pipeline.py
    └── fixtures/
        └── sample_notes.json  # Test notes with known PHI
```

## Critical Edge Cases

The pipeline MUST handle these correctly:

```
# 1. Names embedded in narrative
"Patient's daughter Jennifer flew in from Boston to be at bedside."
→ "Patient's daughter [NAME] flew in from Boston to be at bedside."
# Boston is RETAINED (city allowed in Limited Dataset)

# 2. Provider names (configurable)
"Discussed with Dr. Sarah Chen, attending cardiologist."
→ "Discussed with [PROVIDER], attending cardiologist."  # if provider_names_are_phi: true
→ kept as-is  # if provider_names_are_phi: false

# 3. Dates are NOT PHI in Limited Dataset
"Patient was admitted on 01/15/2024 and discharged 01/20/2024."
→ kept as-is (DO NOT redact)

# 4. Age is NOT PHI in Limited Dataset (even 89+)
"92-year-old male presents with..."
→ kept as-is (DO NOT redact)

# 5. SSN or MRN buried in text
"Per records (MRN 1234567), patient has history of..."
→ "Per records ([MRN]), patient has history of..."

# 6. Mixed: keep clinical, remove identifier
"Patient John Smith, DOB 03/15/1950, diagnosed with CHF stage III."
→ "Patient [NAME], DOB 03/15/1950, diagnosed with CHF stage III."
# DOB retained (date), CHF retained (clinical), only name removed

# 7. Email/URL in notes
"Follow up via john.smith@hospital.org or see portal at https://myhealth.hospital.org/patient/12345"
→ "Follow up via [EMAIL] or see portal at [URL]"

# 8. Do NOT over-redact clinical content
"Patient on metoprolol 25mg BID, lisinopril 10mg daily"
→ kept as-is (medications are clinical, not PHI)

# 9. Device serial numbers
"Medtronic pacemaker S/N ABC123456 implanted 2023-06-15"
→ "Medtronic pacemaker [DEVICE_ID] implanted 2023-06-15"
# Date retained (limited_dataset), serial number removed

# 10. Photo/image references (identifier #17)
"See attached full-face photo from 2024-01-10 showing facial droop"
→ "See attached [PHOTO] from 2024-01-10 showing facial droop"
# Flag photo references; physical characteristics like tattoos also flagged

# 11. Unique identifiers catch-all (#18)
"Patient's Healthix ID H-98765 linked to prior records"
→ "Patient's [OTHER_ID] linked to prior records"
# Any unique ID not covered by categories 1-17

# 12. DEA numbers (identifier #11 — certificate/license)
"Prescribed by Dr. Smith, DEA# AB1234567"
→ "Prescribed by [PROVIDER], [LICENSE]"

# 13. Account numbers in narrative (#10)
"Copay charged to account ending in 4521, invoice #INV-2024-0891"
→ "Copay charged to [ACCOUNT], [ACCOUNT]"

# 14. Safe Harbor mode — dates reduced to year only
# (only applies when deid_mode: safe_harbor)
"Patient was admitted on 01/15/2024 and discharged 01/20/2024."
→ "Patient was admitted in 2024 and discharged in 2024."

# 15. Safe Harbor mode — age 90+ redacted
# (only applies when deid_mode: safe_harbor)
"92-year-old male presents with..."
→ "[AGE_90PLUS]-year-old male presents with..."
```

## Environment Setup

```bash
# Create virtual environment
python -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install spacy presidio-analyzer presidio-anonymizer requests pandas streamlit pydantic pyyaml pytest

# Download spaCy model
python -m spacy download en_core_web_trf

# Install and start Ollama
# macOS: brew install ollama
# Linux: curl -fsSL https://ollama.com/install.sh | sh
ollama serve &

# Pull LLM model
ollama pull llama3.1:8b          # Dev (lightweight, runs on MacBook Air)
# ollama pull llama3.1:70b       # Production (needs GPU server)
# ollama pull medllama2           # Medical-domain fine-tuned (optional)

# Verify Ollama is running
curl http://localhost:11434/api/tags
```

## Development Guidelines

- **Recall over precision**: When in doubt, flag it. A false positive is cheap (unnecessary redaction); a false negative is a compliance violation.
- **Configurable**: Use `config.yaml` for anything institution-specific (MRN patterns, provider name policy, confidence thresholds).
- **Audit everything**: Every redaction logged with: original text, replacement, category, confidence, stage that detected it, reviewer action (if any).
- **Batch-friendly**: Pipeline must handle single notes AND batch CSVs of 10k+ notes.
- **Idempotent**: Running the pipeline twice on the same note should produce the same output.
- **Test edge cases**: The fixtures in `tests/fixtures/sample_notes.json` should cover all examples from the "Critical Edge Cases" section above.

## Commands

```bash
# Run on single note
python -m src.pipeline --input "note text here"

# Run on CSV batch
python scripts/batch_process.py --input data/raw_notes.csv --output data/deid_notes.csv

# Launch QA review UI
streamlit run review/app.py

# Run evaluation
python evaluation/evaluate.py --gold evaluation/data/gold_standard.jsonl --predicted output/predictions.jsonl

# Run tests
pytest tests/ -v
```

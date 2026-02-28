"""Batch processing script for CSV input/output.

Reads a CSV with columns: note_id, note_text (and optional note_type).
Processes each note through the de-identification pipeline.
Outputs a CSV with: note_id, original_text, deidentified_text, findings_json, mode, timestamp.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Add project root to path so we can import src
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.models import DeidMode, NoteInput
from src.pipeline import deidentify

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Batch de-identification of clinical notes from CSV"
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Input CSV file path (must have 'note_id' and 'note_text' columns)",
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="Output CSV file path",
    )
    parser.add_argument(
        "--config", "-c",
        help="Path to config.yaml (default: project root config.yaml)",
    )
    parser.add_argument(
        "--mode",
        choices=["safe_harbor", "limited_dataset"],
        help="Override deid_mode from config",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Load config
    config = load_config(args.config)
    if args.mode:
        config.deid_mode = DeidMode(args.mode)

    # Read input CSV
    logger.info("Reading input from %s", args.input)
    df = pd.read_csv(args.input)

    if "note_id" not in df.columns or "note_text" not in df.columns:
        logger.error("Input CSV must have 'note_id' and 'note_text' columns")
        sys.exit(1)

    # Process each note
    results = []
    errors = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="De-identifying notes"):
        note_id = str(row["note_id"])
        note_text = str(row["note_text"])
        note_type = str(row.get("note_type", "")) if "note_type" in row else None

        try:
            result = deidentify(note_text, config)
            results.append({
                "note_id": note_id,
                "original_text": result.original_text,
                "deidentified_text": result.deidentified_text,
                "findings_json": json.dumps(
                    [f.model_dump(mode="json") for f in result.findings]
                ),
                "mode": result.mode.value,
                "timestamp": result.timestamp.isoformat(),
                "num_findings": len(result.findings),
            })
        except Exception as e:
            logger.error("Error processing note %s: %s", note_id, e)
            errors += 1
            results.append({
                "note_id": note_id,
                "original_text": note_text,
                "deidentified_text": note_text,
                "findings_json": "[]",
                "mode": config.deid_mode.value,
                "timestamp": "",
                "num_findings": 0,
            })

    # Write output
    out_df = pd.DataFrame(results)
    out_df.to_csv(args.output, index=False)
    logger.info(
        "Processed %d notes (%d errors). Output written to %s",
        len(df), errors, args.output,
    )


if __name__ == "__main__":
    main()

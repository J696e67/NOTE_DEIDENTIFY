"""Main pipeline orchestrator: wires Stage 1 → Stage 2 → Stage 3.

Supports single-note and batch processing with CLI interface.
"""

import argparse
import json
import logging
import sys
from typing import Optional

from src.config import Config, load_config
from src.models import DeidResult, NoteInput
from src.stage1_ner import run_stage1
from src.stage2_llm import run_stage2
from src.stage3_postprocess import run_postprocess

logger = logging.getLogger(__name__)


def deidentify(text: str, config: Optional[Config] = None) -> DeidResult:
    """De-identify a single clinical note.

    Runs the full pipeline: Stage 1 (NER) → Stage 2 (LLM) → Stage 3 (post-process).
    If Ollama is unavailable, Stage 2 is silently skipped.

    Args:
        text: Raw clinical note text.
        config: Pipeline configuration. Loads from config.yaml if not provided.

    Returns:
        DeidResult with de-identified text, findings, and audit metadata.
    """
    if config is None:
        config = load_config()

    # Stage 1: Rule-based + NER
    logger.info("Running Stage 1: NER detection")
    stage1_findings = run_stage1(text, config)
    logger.info("Stage 1 found %d PHI instances", len(stage1_findings))

    # Stage 2: LLM refinement (skip if Ollama unavailable)
    logger.info("Running Stage 2: LLM refinement")
    stage2_findings = run_stage2(text, stage1_findings, config)
    logger.info("Stage 2 found %d additional PHI instances", len(stage2_findings))

    # Combine all findings
    all_findings = stage1_findings + stage2_findings

    # Stage 3: Post-process (merge, deduplicate, apply replacements)
    logger.info("Running Stage 3: Post-processing")
    result = run_postprocess(text, all_findings, config)

    return result


def deidentify_batch(
    notes: list[NoteInput], config: Optional[Config] = None
) -> list[DeidResult]:
    """Process multiple notes through the pipeline.

    Args:
        notes: List of NoteInput objects.
        config: Pipeline configuration. Loads from config.yaml if not provided.

    Returns:
        List of DeidResult objects, one per input note.
    """
    if config is None:
        config = load_config()

    results = []
    for i, note in enumerate(notes):
        logger.info("Processing note %d/%d (ID: %s)", i + 1, len(notes), note.note_id)
        try:
            result = deidentify(note.text, config)
            result.note_id = note.note_id
            results.append(result)
        except Exception as e:
            logger.error("Error processing note %s: %s", note.note_id, e)
            results.append(DeidResult(
                note_id=note.note_id,
                original_text=note.text,
                deidentified_text=note.text,
                findings=[],
                mode=config.deid_mode,
            ))
    return results


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Clinical Notes De-identification Pipeline"
    )
    parser.add_argument(
        "--input", "-i",
        help="Input text to de-identify (inline string)",
    )
    parser.add_argument(
        "--file", "-f",
        help="Input file path (plain text)",
    )
    parser.add_argument(
        "--output", "-o",
        help="Output file path (default: stdout)",
    )
    parser.add_argument(
        "--config", "-c",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--mode",
        choices=["safe_harbor", "limited_dataset"],
        help="Override deid_mode from config",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full result as JSON (includes findings)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Load config
    config = load_config(args.config)
    if args.mode:
        from src.models import DeidMode
        config.deid_mode = DeidMode(args.mode)

    # Get input text
    if args.input:
        text = args.input
    elif args.file:
        with open(args.file) as f:
            text = f.read()
    else:
        parser.error("Either --input or --file is required")
        return

    # Run pipeline
    result = deidentify(text, config)

    # Format output
    if args.json:
        output = result.model_dump_json(indent=2)
    else:
        output = result.deidentified_text

    # Write output
    if args.output:
        with open(args.output, "w") as f:
            f.write(output)
        print(f"Output written to {args.output}", file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()

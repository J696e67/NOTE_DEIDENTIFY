"""Evaluation scoring script.

Calculates Recall, Precision, F1 — overall and per-category.
Uses span-level matching with configurable overlap threshold.

Usage:
    python evaluation/evaluate.py \
        --gold evaluation/data/gold_standard.jsonl \
        --predicted output/predictions.jsonl
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def spans_overlap(gold_start, gold_end, pred_start, pred_end) -> bool:
    """Check if two spans have any overlap."""
    return gold_start < pred_end and pred_start < gold_end


def evaluate(
    gold_data: list[dict],
    pred_data: list[dict],
    overlap_threshold: float = 0.0,
) -> dict:
    """Evaluate predictions against gold standard.

    Args:
        gold_data: List of gold annotations, each with note_id, text, phi_spans.
        pred_data: List of predictions in the same format.
        overlap_threshold: Minimum overlap ratio to count as a match (0.0 = any overlap).

    Returns:
        Dictionary with overall and per-category metrics.
    """
    # Index predictions by note_id
    pred_by_note = {}
    for item in pred_data:
        pred_by_note[item["note_id"]] = item.get("phi_spans", [])

    # Track matches
    total_tp = 0
    total_fp = 0
    total_fn = 0
    category_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    false_negatives = []

    for gold_item in gold_data:
        note_id = gold_item["note_id"]
        gold_spans = gold_item.get("phi_spans", [])
        pred_spans = pred_by_note.get(note_id, [])

        # Track which predictions have been matched
        matched_preds = set()

        for gold_span in gold_spans:
            gs, ge = gold_span["start"], gold_span["end"]
            gcat = gold_span["category"]
            found_match = False

            for j, pred_span in enumerate(pred_spans):
                if j in matched_preds:
                    continue
                ps, pe = pred_span["start"], pred_span["end"]

                if spans_overlap(gs, ge, ps, pe):
                    # Check overlap ratio if threshold > 0
                    if overlap_threshold > 0:
                        overlap_start = max(gs, ps)
                        overlap_end = min(ge, pe)
                        overlap_len = max(0, overlap_end - overlap_start)
                        gold_len = ge - gs
                        if gold_len > 0 and overlap_len / gold_len < overlap_threshold:
                            continue

                    found_match = True
                    matched_preds.add(j)
                    total_tp += 1
                    category_stats[gcat]["tp"] += 1
                    break

            if not found_match:
                total_fn += 1
                category_stats[gcat]["fn"] += 1
                false_negatives.append({
                    "note_id": note_id,
                    "text": gold_item.get("text", "")[gs:ge],
                    "start": gs,
                    "end": ge,
                    "category": gcat,
                })

        # Unmatched predictions are false positives
        for j, pred_span in enumerate(pred_spans):
            if j not in matched_preds:
                total_fp += 1
                pcat = pred_span.get("category", "UNKNOWN")
                category_stats[pcat]["fp"] += 1

    # Calculate metrics
    def calc_metrics(tp, fp, fn):
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return {"recall": recall, "precision": precision, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    overall = calc_metrics(total_tp, total_fp, total_fn)

    per_category = {}
    for cat, stats in sorted(category_stats.items()):
        per_category[cat] = calc_metrics(stats["tp"], stats["fp"], stats["fn"])

    return {
        "overall": overall,
        "per_category": per_category,
        "false_negatives": false_negatives,
        "num_gold_notes": len(gold_data),
        "num_pred_notes": len(pred_data),
    }


def print_report(results: dict):
    """Print a formatted evaluation report."""
    overall = results["overall"]
    print("=" * 70)
    print("DE-IDENTIFICATION EVALUATION REPORT")
    print("=" * 70)
    print(f"\nNotes evaluated: {results['num_gold_notes']}")
    print(f"Notes predicted: {results['num_pred_notes']}")

    print(f"\n{'OVERALL METRICS':=^70}")
    print(f"  Recall:    {overall['recall']:.4f}  (target: >= 0.98)")
    print(f"  Precision: {overall['precision']:.4f}  (target: >= 0.90)")
    print(f"  F1:        {overall['f1']:.4f}  (target: >= 0.94)")
    print(f"  TP: {overall['tp']}  FP: {overall['fp']}  FN: {overall['fn']}")

    print(f"\n{'PER-CATEGORY METRICS':=^70}")
    print(f"  {'Category':<20} {'Recall':>8} {'Precision':>10} {'F1':>8} {'TP':>5} {'FP':>5} {'FN':>5}")
    print("  " + "-" * 62)
    for cat, metrics in results["per_category"].items():
        print(
            f"  {cat:<20} {metrics['recall']:>8.4f} {metrics['precision']:>10.4f} "
            f"{metrics['f1']:>8.4f} {metrics['tp']:>5} {metrics['fp']:>5} {metrics['fn']:>5}"
        )

    if results["false_negatives"]:
        print(f"\n{'FALSE NEGATIVES (MISSED PHI)':=^70}")
        for fn in results["false_negatives"][:20]:
            print(f"  Note {fn['note_id']}: [{fn['category']}] \"{fn['text']}\" @ {fn['start']}-{fn['end']}")
        if len(results["false_negatives"]) > 20:
            print(f"  ... and {len(results['false_negatives']) - 20} more")

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate de-identification results")
    parser.add_argument(
        "--gold", required=True,
        help="Path to gold standard JSONL file",
    )
    parser.add_argument(
        "--predicted", required=True,
        help="Path to predictions JSONL file",
    )
    parser.add_argument(
        "--overlap-threshold", type=float, default=0.0,
        help="Minimum overlap ratio for a match (0.0 = any overlap)",
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation/results",
        help="Directory to save results",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Load data
    with open(args.gold) as f:
        gold_data = [json.loads(line) for line in f if line.strip()]

    with open(args.predicted) as f:
        pred_data = [json.loads(line) for line in f if line.strip()]

    # Evaluate
    results = evaluate(gold_data, pred_data, args.overlap_threshold)

    # Print report
    print_report(results)

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"eval_results_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()

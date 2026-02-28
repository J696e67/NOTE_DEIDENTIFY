"""Utility functions for text span operations and offset math."""

from src.models import PHIFinding


def spans_overlap(a: PHIFinding, b: PHIFinding) -> bool:
    """Check if two findings have overlapping character spans."""
    return a.start < b.end and b.start < a.end


def merge_overlapping_spans(findings: list[PHIFinding]) -> list[PHIFinding]:
    """Merge overlapping findings using longest-match-wins strategy.

    Resolution rules:
    1. If one span fully contains the other, keep the containing (longer) span.
    2. For partial overlaps, keep the higher-confidence one.
    3. For identical spans, prefer the higher-confidence one.
    """
    if not findings:
        return []

    # Sort by start position, then by span length (longer first)
    sorted_findings = sorted(findings, key=lambda f: (f.start, -(f.end - f.start)))
    merged: list[PHIFinding] = []

    for finding in sorted_findings:
        if not merged:
            merged.append(finding)
            continue

        last = merged[-1]
        if not spans_overlap(last, finding):
            merged.append(finding)
            continue

        # Overlapping — determine containment
        last_contains_finding = last.start <= finding.start and finding.end <= last.end
        finding_contains_last = finding.start <= last.start and last.end <= finding.end

        if last_contains_finding:
            # Last span fully contains the new one — keep last (longer span),
            # unless they're identical spans and the new one has higher confidence
            if last.start == finding.start and last.end == finding.end:
                if finding.confidence > last.confidence:
                    merged[-1] = finding
        elif finding_contains_last:
            # New span fully contains the last one — replace with new (longer span)
            merged[-1] = finding
        else:
            # Partial overlap — keep higher confidence; on tie, keep longer span
            if finding.confidence > last.confidence or (
                finding.confidence == last.confidence
                and (finding.end - finding.start) > (last.end - last.start)
            ):
                merged[-1] = finding

    return merged


def apply_replacements(text: str, findings: list[PHIFinding]) -> str:
    """Apply PHI replacements to text.

    Processes spans in reverse order (right to left) to preserve character offsets.
    """
    # Sort by start position descending so replacements don't shift offsets
    sorted_findings = sorted(findings, key=lambda f: f.start, reverse=True)

    result = text
    for finding in sorted_findings:
        tag = f"[{finding.category.value}]"
        result = result[:finding.start] + tag + result[finding.end:]

    return result

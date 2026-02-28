"""Tests for Stage 2: LLM refinement via Ollama (mocked)."""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.config import Config, OllamaConfig, ConfidenceThresholds
from src.models import DeidMode, PHICategory, PHIFinding
from src.stage2_llm import (
    build_system_prompt,
    build_user_prompt,
    run_stage2,
    _parse_response,
)


def _make_config(mode: str = "limited_dataset") -> Config:
    return Config(
        deid_mode=DeidMode(mode),
        provider_names_are_phi=True,
        confidence_thresholds=ConfidenceThresholds(),
        ollama=OllamaConfig(),
    )


def _make_finding(text: str, start: int, end: int, category: str = "NAME") -> PHIFinding:
    return PHIFinding(
        text=text, start=start, end=end,
        category=PHICategory(category), confidence=0.9,
        reasoning="test", stage="ner",
    )


class TestPromptBuilding:
    def test_system_prompt_limited_dataset(self):
        prompt = build_system_prompt(_make_config("limited_dataset"))
        assert "limited_dataset" in prompt
        assert "RETAIN" in prompt

    def test_system_prompt_safe_harbor(self):
        prompt = build_system_prompt(_make_config("safe_harbor"))
        assert "safe_harbor" in prompt

    def test_user_prompt_with_findings(self):
        text = "Patient John Smith was admitted."
        findings = [_make_finding("John Smith", 8, 18)]
        prompt = build_user_prompt(text, findings)
        assert text in prompt
        assert "John Smith" in prompt
        assert "ALREADY DETECTED" in prompt

    def test_user_prompt_without_findings(self):
        text = "Patient was admitted."
        prompt = build_user_prompt(text, [])
        assert text in prompt
        assert "No PHI was detected" in prompt


class TestResponseParsing:
    def test_valid_response(self):
        text = "Patient Jennifer was seen by Dr. Smith on Monday."
        raw = json.dumps({
            "findings": [
                {
                    "text": "Jennifer",
                    "start": 8,
                    "end": 16,
                    "category": "NAME",
                    "confidence": 0.85,
                    "reasoning": "Patient's first name"
                }
            ]
        })
        findings = _parse_response(raw, text)
        assert len(findings) == 1
        assert findings[0].text == "Jennifer"
        assert findings[0].category == PHICategory.NAME
        assert findings[0].stage == "llm"

    def test_empty_findings(self):
        raw = '{"findings": []}'
        findings = _parse_response(raw, "Some text here.")
        assert findings == []

    def test_invalid_json(self):
        findings = _parse_response("not json at all", "Some text.")
        assert findings == []

    def test_missing_findings_key(self):
        raw = '{"results": []}'
        findings = _parse_response(raw, "Some text.")
        assert findings == []

    def test_invalid_category_skipped(self):
        raw = json.dumps({
            "findings": [
                {
                    "text": "test",
                    "start": 0,
                    "end": 4,
                    "category": "INVALID_CATEGORY",
                    "confidence": 0.5,
                    "reasoning": "test"
                }
            ]
        })
        findings = _parse_response(raw, "test text here")
        assert len(findings) == 0

    def test_offset_correction(self):
        """LLM returns wrong offsets but correct text — should auto-correct."""
        text = "Contact Dr. Sarah at the clinic."
        raw = json.dumps({
            "findings": [
                {
                    "text": "Sarah",
                    "start": 999,
                    "end": 1004,
                    "category": "NAME",
                    "confidence": 0.8,
                    "reasoning": "Name"
                }
            ]
        })
        findings = _parse_response(raw, text)
        assert len(findings) == 1
        assert findings[0].start == 12
        assert findings[0].end == 17


class TestOllamaIntegration:
    @patch("src.stage2_llm._call_ollama")
    def test_successful_call(self, mock_call):
        text = "Patient Jennifer was seen today."
        mock_call.return_value = json.dumps({
            "findings": [
                {
                    "text": "Jennifer",
                    "start": 8,
                    "end": 16,
                    "category": "NAME",
                    "confidence": 0.9,
                    "reasoning": "Patient name"
                }
            ]
        })
        findings = run_stage2(text, [], _make_config())
        assert len(findings) == 1
        assert findings[0].text == "Jennifer"

    @patch("src.stage2_llm._call_ollama")
    def test_ollama_unreachable(self, mock_call):
        """Pipeline should still work when Ollama is down."""
        mock_call.return_value = None
        findings = run_stage2("Some note text.", [], _make_config())
        assert findings == []

    @patch("src.stage2_llm._call_ollama")
    def test_malformed_json_retry(self, mock_call):
        """Should retry once on malformed JSON."""
        mock_call.side_effect = [
            "not valid json",
            json.dumps({"findings": []}),
        ]
        findings = run_stage2("Some note.", [], _make_config())
        assert findings == []
        assert mock_call.call_count == 2

    @patch("src.stage2_llm._call_ollama")
    def test_empty_findings_no_retry(self, mock_call):
        """Valid empty response should not trigger retry."""
        mock_call.return_value = '{"findings": []}'
        findings = run_stage2("Some note.", [], _make_config())
        assert findings == []
        assert mock_call.call_count == 1

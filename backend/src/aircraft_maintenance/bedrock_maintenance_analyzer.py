"""
Cohere-powered aircraft maintenance analyzer.

The analyzer extracts text from the maintenance manual PDF locally, then sends
that text together with engineering analytics to Cohere. The model returns JSON.
"""

from __future__ import annotations

import json
import logging
from io import BytesIO
from pathlib import Path
from typing import Any


import cohere
from pypdf import PdfReader


logger = logging.getLogger(__name__)


class AircraftMaintenanceAnalyzer:
    """Generate AI maintenance reports using Cohere and a maintenance manual PDF."""

    def __init__(
        self,
        cohere_client: cohere.ClientV2,
        model_id: str,
        manual_pdf_path: str | Path,
        temperature: float = 0.2,
        max_tokens: int = 2_000,
    ) -> None:
        self.cohere_client = cohere_client
        self.model_id = model_id
        self.manual_pdf_path = Path(manual_pdf_path)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def load_manual(self) -> bytes:
        """Load the complete aircraft maintenance manual PDF as bytes."""
        if not self.manual_pdf_path.exists():
            raise FileNotFoundError(
                f"Maintenance manual not found: {self.manual_pdf_path}"
            )

        if self.manual_pdf_path.suffix.lower() != ".pdf":
            raise ValueError(
                "Maintenance manual must be a PDF file. "
                f"Received: {self.manual_pdf_path}"
            )

        logger.info("Loading maintenance manual: %s", self.manual_pdf_path)
        return self.manual_pdf_path.read_bytes()

    @staticmethod
    def _extract_manual_text(manual_bytes: bytes) -> str:
        """Extract searchable text from the PDF for Cohere chat input."""
        try:
            reader = PdfReader(BytesIO(manual_bytes))
            pages = [
                page.extract_text() or ""
                for page in reader.pages
            ]
            manual_text = "\n\n".join(pages).strip()
        except Exception as exc:
            raise ValueError(f"Unable to read maintenance manual PDF: {exc}") from exc

        if not manual_text:
            raise ValueError(
                "No extractable text was found in the maintenance manual PDF. "
                "If the PDF is scanned, run OCR on it before using Cohere."
            )
        return manual_text

    def build_prompt(self, engineering_analytics: dict[str, Any], manual_text: str) -> str:
        """Build the model prompt from engineering analytics JSON."""
        analytics_json = json.dumps(
            engineering_analytics,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

        return f"""
You are a Senior Aircraft Maintenance Engineer.

Your task is to generate a professional aircraft maintenance engineering report
using two inputs:

1. Engineering Analytics JSON provided below.
2. The extracted text of the internal Aircraft Maintenance Manual PDF, provided below.

Important rules:
- Compare every engineering parameter in the analytics JSON against the
  thresholds, safe operating limits, risk matrix, decision trees, inspection
  procedures, failure modes, and maintenance actions defined in the manual.
- Use only thresholds and maintenance procedures found in the attached manual.
- Do not invent thresholds, limits, failure modes, or maintenance actions.
- If a required threshold or procedure is unavailable in the manual, state that
  explicitly in the JSON output.
- Prioritize maintenance actions when multiple actions apply.
- Determine whether the aircraft status is one of:
  SAFE, MONITOR, MAINTENANCE REQUIRED, GROUND AIRCRAFT.
- Produce a final flight decision for the operations dashboard. The decision
  must clearly state whether the aircraft may fly now, may fly with monitoring,
  or must not fly until maintenance is completed.
- Return JSON only. Do not include Markdown, prose outside JSON, or code fences.

Required analysis:
- Health Status
- Failure Severity
- Threshold Violations
- Maintenance Recommendation
- Flight Readiness
- Final Fly / No-Fly Decision
- Inspection Required
- Root Cause
- Confidence
- Generated Work Order

Engineering Analytics JSON:
{analytics_json}

Return exactly one JSON object with this schema:
{{
  "aircraft": "string",
  "aircraft_model": "string",
  "health_status": "SAFE | MONITOR | MAINTENANCE REQUIRED | GROUND AIRCRAFT",
  "risk_level": "LOW | MEDIUM | HIGH | CRITICAL | UNKNOWN",
  "safe_for_next_flight": true,
  "final_flight_decision": {{
    "decision": "CLEARED_TO_FLY | FLY_WITH_MONITORING | MAINTENANCE_REQUIRED_BEFORE_FLIGHT | GROUND_AIRCRAFT",
    "can_fly_now": true,
    "ui_statement": "string",
    "required_before_next_flight": "string",
    "decision_rationale": "string"
  }},
  "overall_summary": "string",
  "threshold_violations": [
    {{
      "parameter": "string",
      "observed_value": "number or string",
      "manual_threshold": "string",
      "severity": "LOW | MEDIUM | HIGH | CRITICAL | UNKNOWN",
      "manual_reference": "string",
      "explanation": "string"
    }}
  ],
  "root_cause": {{
    "most_likely_cause": "string",
    "supporting_evidence": ["string"],
    "manual_reference": "string"
  }},
  "maintenance_actions": [
    {{
      "priority": 1,
      "action": "string",
      "reason": "string",
      "manual_reference": "string"
    }}
  ],
  "inspection_checklist": [
    {{
      "step": 1,
      "inspection_item": "string",
      "acceptance_criteria": "string",
      "manual_reference": "string"
    }}
  ],
  "work_order": {{
    "title": "string",
    "aircraft_id": "string",
    "work_order_type": "INSPECTION | REPAIR | MONITORING | GROUNDING",
    "priority": "LOW | MEDIUM | HIGH | CRITICAL",
    "tasks": ["string"],
    "required_parts_or_tools": ["string"],
    "estimated_maintenance_category": "string"
  }},
  "confidence": {{
    "score": 0.0,
    "rationale": "string",
    "missing_information": ["string"]
  }}
}}
""".strip()

    def analyze(self, engineering_analytics: dict[str, Any]) -> dict[str, Any]:
        """Generate a structured AI maintenance report from analytics and PDF."""
        manual_bytes = self.load_manual()
        manual_text = self._extract_manual_text(manual_bytes)
        prompt = self.build_prompt(engineering_analytics, manual_text)

        try:
            logger.info("Invoking Cohere model: %s", self.model_id)
            response = self.cohere_client.chat(
                model=self.model_id,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            logger.exception("Cohere invocation failed")
            raise RuntimeError(
                f"Unable to invoke Cohere model '{self.model_id}': {exc}"
            ) from exc

        response_text = self._extract_response_text(response)
        return self._parse_json_response(response_text)

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        """Extract text from a Cohere V2 chat response."""
        try:
            content = response.message.content
        except (AttributeError, TypeError) as exc:
            raise ValueError("Cohere response did not contain message content") from exc

        text_parts: list[str] = []
        for block in content or []:
            if isinstance(block, dict):
                value = block.get("text")
            else:
                value = getattr(block, "text", None)
            if value:
                text_parts.append(value)

        response_text = "\n".join(text_parts).strip()
        if not response_text:
            raise ValueError("Cohere returned an empty response")
        return response_text

    @staticmethod
    def _parse_json_response(response_text: str) -> dict[str, Any]:
        """Parse and validate the JSON-only model response."""
        cleaned = response_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.error("Model returned non-JSON response: %s", response_text)
            raise ValueError("Cohere response was not valid JSON") from exc

        if not isinstance(parsed, dict):
            raise ValueError("Cohere response JSON must be an object")
        return parsed

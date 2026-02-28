"""Pydantic models for the clinical de-identification pipeline."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DeidMode(str, Enum):
    """De-identification mode."""
    SAFE_HARBOR = "safe_harbor"
    LIMITED_DATASET = "limited_dataset"


class PHICategory(str, Enum):
    """The 18 HIPAA identifiers per Mount Sinai policy."""
    NAME = "NAME"
    ADDRESS = "ADDRESS"
    DATE = "DATE"
    PHONE = "PHONE"
    FAX = "FAX"
    EMAIL = "EMAIL"
    SSN = "SSN"
    MRN = "MRN"
    HEALTHPLAN_ID = "HEALTHPLAN_ID"
    ACCOUNT = "ACCOUNT"
    LICENSE = "LICENSE"
    VEHICLE_ID = "VEHICLE_ID"
    DEVICE_ID = "DEVICE_ID"
    URL = "URL"
    IP = "IP"
    BIOMETRIC = "BIOMETRIC"
    PHOTO = "PHOTO"
    OTHER_ID = "OTHER_ID"
    # Special categories for Safe Harbor mode
    AGE_90PLUS = "AGE_90PLUS"
    PROVIDER = "PROVIDER"


class PHIFinding(BaseModel):
    """A single detected PHI span."""
    text: str = Field(description="Exact text span detected as PHI")
    start: int = Field(description="Character offset start")
    end: int = Field(description="Character offset end")
    category: PHICategory = Field(description="PHI category from the 18 HIPAA identifiers")
    confidence: float = Field(ge=0.0, le=1.0, description="Detection confidence score")
    reasoning: str = Field(default="", description="Brief explanation of why this was flagged")
    stage: str = Field(default="unknown", description="Detection stage: 'ner', 'llm', or 'postprocess'")


class NoteInput(BaseModel):
    """Input note for processing."""
    note_id: str = Field(description="Unique identifier for the note")
    text: str = Field(description="Raw clinical note text")
    note_type: Optional[str] = Field(default=None, description="Type of note (e.g., progress, H&P, discharge)")


class ReviewAction(str, Enum):
    """Human reviewer action."""
    APPROVE = "approve"
    REJECT = "reject"
    RECATEGORIZE = "recategorize"


class ReviewDecision(BaseModel):
    """A human reviewer's decision on a flagged finding."""
    finding_index: int
    action: ReviewAction
    new_category: Optional[PHICategory] = None
    reviewer_id: str
    timestamp: datetime = Field(default_factory=datetime.now)


class DeidResult(BaseModel):
    """Result of de-identifying a single note."""
    note_id: Optional[str] = None
    original_text: str
    deidentified_text: str
    findings: list[PHIFinding] = Field(default_factory=list)
    mode: DeidMode
    timestamp: datetime = Field(default_factory=datetime.now)
    review_decisions: list[ReviewDecision] = Field(default_factory=list)

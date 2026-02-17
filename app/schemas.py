from pydantic import BaseModel, Field
from typing import List, Optional

class ValidationResult(BaseModel):
    min_resolution: bool
    blur_check: bool
    garment_detected: bool
    framing_correct: bool
    no_garment_issue: bool
    no_human_parts: bool
    full_garment_visible: bool
    single_garment: bool
    analysis_logs: str
    confidence_score: float = Field(..., ge=0, le=100)
    failure_reasons: List[str] = []

class APIResponse(BaseModel):
    status: str
    score: float
    reasons: List[str]
    analysis_logs: Optional[str] = None

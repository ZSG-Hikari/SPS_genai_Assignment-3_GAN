from pydantic import BaseModel, Field
from typing import List

class GenerateRequest(BaseModel):
    n: int = Field(8, ge=1, le=64)

class GenerateResponse(BaseModel):
    images_base64: List[str]

class HealthResponse(BaseModel):
    status: str
    device: str
    has_weights: bool

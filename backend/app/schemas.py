from typing import Optional
from pydantic import BaseModel

class OcrResponse(BaseModel):
    text: str
    inference_time_ms: int
    model_name: Optional[str] = None
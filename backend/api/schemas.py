from pydantic import BaseModel
from typing import Optional


class InvestigationCreate(BaseModel):
    target_value: str
    target_type: Optional[str] = None  # détecté automatiquement si absent

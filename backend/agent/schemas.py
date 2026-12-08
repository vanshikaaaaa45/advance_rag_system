"""
agent/schemas.py — Pydantic v2 structured output schemas for LangGraph nodes.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    route: Literal["vectorstore", "direct", "websearch"] = Field(
        default="vectorstore",
        description="Where to route the user query.",
    )
    needs_hyde: bool = Field(
        default=True,
        description="False when query contains exact codes, IDs, or symbols that should be searched verbatim.",
    )
    reason: str = Field(
        default="",
        description="Short rationale for the routing decision.",
    )


class ChunkGrade(BaseModel):
    chunk_index: int = Field(..., ge=0, description="0-based index of the chunk being graded.")
    relevant: bool = Field(..., description="True if chunk helps answer the question.")
    reason: str = Field(default="", description="Brief relevance rationale.")


class BatchDocumentGrades(BaseModel):
    grades: list[ChunkGrade] = Field(default_factory=list)


class GroundingVerdict(BaseModel):
    is_grounded: bool = Field(
        default=True,
        description="True only if all factual claims in the answer are supported by the context.",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Any specific claims not supported by the context.",
    )
    reason: str = Field(default="", description="Short verification summary.")


class CitationItem(BaseModel):
    source_index: int
    source: str
    source_type: str = "unknown"
    page: Optional[int] = None
    sheet_name: Optional[str] = None
    section: Optional[str] = None
    chunk_id: str = ""
    score: float = 0.0
    snippet: str = ""


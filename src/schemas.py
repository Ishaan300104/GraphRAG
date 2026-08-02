"""Pydantic request/response models for the API (the data 'contracts')."""

from pydantic import BaseModel


class QueryRequest(BaseModel):
    """Incoming query. Fields: question text, optional top_k override."""

    question: str
    top_k: int | None = None


class Source(BaseModel):
    """A retrieved source page. Fields: document name, page number, relevance score."""

    document: str
    page: int
    score: float


class QueryResponse(BaseModel):
    """Answer returned to the client. Fields: the answer text and the source pages used."""

    answer: str
    sources: list[Source]


class UploadResponse(BaseModel):
    """Result of ingesting a document. Fields: document name and number of pages indexed."""

    document: str
    pages_indexed: int

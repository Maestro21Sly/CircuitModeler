"""Schema dataclasses and JSON schema definitions."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ExtractedPage:
    page_num: int
    text: str
    raw_text: str


@dataclass
class ExtractedPdf:
    source_file: str
    source_path: str
    document_type: str
    num_pages: int
    pages: list[ExtractedPage]


@dataclass
class QuestionCandidate:
    id: str
    source_file: str
    source_path: str
    document_type: str
    page_start: int
    page_end: int
    question_text: str
    candidate_type: str = "question"
    needs_manual_review: bool = True
    heuristic_score: int = 0
    heuristic_signals: list[str] = field(default_factory=list)


@dataclass
class RetrievalChunk:
    id: str
    source_file: str
    source_path: str
    document_type: str
    page_start: int
    page_end: int
    topic_hint: str
    text: str
    word_count: int


@dataclass
class AnnotationTemplate:
    id: str
    question_text: str
    source_file: str
    source_path: str
    document_type: str
    page_start: int
    page_end: int
    device_family: str | None = None
    topology: str | None = None
    analysis_type: list[str] = field(default_factory=list)
    known_parameters: dict[str, str] = field(default_factory=dict)
    requested_outputs: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    required_symbolic_elements: list[str] = field(default_factory=list)
    notes: str = ""


EXTRACTED_PDF_JSON_SCHEMA = {
    "type": "object",
    "required": ["source_file", "source_path", "document_type", "num_pages", "pages"],
    "properties": {
        "source_file": {"type": "string"},
        "source_path": {"type": "string"},
        "document_type": {"type": "string"},
        "num_pages": {"type": "integer"},
        "pages": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["page_num", "text", "raw_text"],
                "properties": {
                    "page_num": {"type": "integer"},
                    "text": {"type": "string"},
                    "raw_text": {"type": "string"},
                },
            },
        },
    },
}


QUESTION_CANDIDATE_JSON_SCHEMA = {
    "type": "object",
    "required": [
        "id",
        "source_file",
        "source_path",
        "document_type",
        "page_start",
        "page_end",
        "question_text",
        "candidate_type",
        "needs_manual_review",
    ],
    "properties": {
        "id": {"type": "string"},
        "source_file": {"type": "string"},
        "source_path": {"type": "string"},
        "document_type": {"type": "string"},
        "page_start": {"type": "integer"},
        "page_end": {"type": "integer"},
        "question_text": {"type": "string"},
        "candidate_type": {"type": "string"},
        "needs_manual_review": {"type": "boolean"},
        "heuristic_score": {"type": "integer"},
        "heuristic_signals": {"type": "array", "items": {"type": "string"}},
    },
}


RETRIEVAL_CHUNK_JSON_SCHEMA = {
    "type": "object",
    "required": [
        "id",
        "source_file",
        "source_path",
        "document_type",
        "page_start",
        "page_end",
        "topic_hint",
        "text",
        "word_count",
    ],
    "properties": {
        "id": {"type": "string"},
        "source_file": {"type": "string"},
        "source_path": {"type": "string"},
        "document_type": {"type": "string"},
        "page_start": {"type": "integer"},
        "page_end": {"type": "integer"},
        "topic_hint": {"type": "string"},
        "text": {"type": "string"},
        "word_count": {"type": "integer"},
    },
}


ANNOTATION_TEMPLATE_JSON_SCHEMA = {
    "type": "object",
    "required": [
        "id",
        "question_text",
        "source_file",
        "source_path",
        "document_type",
        "page_start",
        "page_end",
        "analysis_type",
        "known_parameters",
        "requested_outputs",
        "assumptions",
        "required_symbolic_elements",
        "notes",
    ],
    "properties": {
        "id": {"type": "string"},
        "question_text": {"type": "string"},
        "source_file": {"type": "string"},
        "source_path": {"type": "string"},
        "document_type": {"type": "string"},
        "page_start": {"type": "integer"},
        "page_end": {"type": "integer"},
        "device_family": {"type": ["string", "null"]},
        "topology": {"type": ["string", "null"]},
        "analysis_type": {"type": "array", "items": {"type": "string"}},
        "known_parameters": {"type": "object"},
        "requested_outputs": {"type": "array", "items": {"type": "string"}},
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "required_symbolic_elements": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
    },
}


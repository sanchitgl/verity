"""Document input: pages of text, with the source file as reference.

Parsing and OCR stay outside the framework. A user with PDFs plugs
in a parser that turns a file into pages of text; the framework
ships a plain text parser and treats a PDF path as a pass-through
reference that still needs a parser plugin to produce text. Pages
may carry an image reference and rotation metadata, which the
orientation stage reads and corrects.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Page(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    number: int = Field(ge=1)
    text: str = ""
    image_ref: str = ""
    rotation: int = 0  # degrees clockwise the page is known to be rotated

    @model_validator(mode="after")
    def _check_rotation(self) -> "Page":
        if self.rotation % 90 != 0:
            raise ValueError("page rotation must be a multiple of 90 degrees")
        return self


class DocumentInput(BaseModel):
    """One document as ordered pages of extracted text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str
    pages: list[Page] = Field(min_length=1)
    source_path: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_text(cls, text: str, doc_id: str = "doc",
                  source_path: str = "") -> "DocumentInput":
        return cls(doc_id=doc_id, pages=[Page(number=1, text=text)],
                   source_path=source_path)

    @classmethod
    def from_pages(cls, pages: list[str], doc_id: str = "doc",
                   source_path: str = "") -> "DocumentInput":
        return cls(doc_id=doc_id,
                   pages=[Page(number=i + 1, text=text)
                          for i, text in enumerate(pages)],
                   source_path=source_path)

    def page_text(self, number: int | None) -> str | None:
        if number is None:
            return None
        for page in self.pages:
            if page.number == number:
                return page.text
        return None

    def render(self) -> str:
        """Pages with explicit markers so models can cite page numbers."""
        return "\n\n".join(f"[page {page.number}]\n{page.text}"
                           for page in self.pages)

    @property
    def char_count(self) -> int:
        return sum(len(page.text) for page in self.pages)


@runtime_checkable
class Parser(Protocol):
    """Turns a file into a DocumentInput. Bring your own PDF or OCR
    stack; the framework only needs pages of text back."""

    def parse(self, path: str | Path) -> DocumentInput:
        ...


class TextFileParser:
    """Reads .txt and .md files. A form feed character splits pages."""

    def parse(self, path: str | Path) -> DocumentInput:
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8")
        return DocumentInput.from_pages(text.split("\f"),
                                        doc_id=file_path.stem,
                                        source_path=str(file_path))


class ParserRequiredError(RuntimeError):
    """The input needs a parser plugin before the pipeline can run."""


def load_document(path: str | Path, parser: Parser | None = None) -> DocumentInput:
    """Load one document from disk.

    Text files load directly. Anything else, including PDF, goes to
    the supplied parser plugin; without one this raises with the
    reason, because silently treating a PDF as text would poison
    every later stage.
    """
    file_path = Path(path)
    if parser is not None:
        return parser.parse(file_path)
    if file_path.suffix.lower() in {".txt", ".md"}:
        return TextFileParser().parse(file_path)
    raise ParserRequiredError(
        f"{file_path} needs a parser plugin to produce page text; "
        "pass parser= to load_document or hand the workflow a "
        "DocumentInput built from your own extraction")

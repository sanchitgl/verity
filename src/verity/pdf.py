"""Bounded, in-memory PDF reading. PDFium is not thread safe."""
from __future__ import annotations

import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock

from .documents import DocumentInput, Page, ParserRequiredError

_LOCK = Lock()


@dataclass(frozen=True)
class PdfParser:
    """Keep embedded text and, by default, render one JPEG per page."""

    render: bool = True
    dpi: int = 144
    max_edge: int = 2048
    max_pages: int = 20
    max_bytes: int = 32 * 1024 * 1024
    max_image_bytes: int = 12 * 1024 * 1024

    def __post_init__(self):
        for key in ("dpi", "max_edge", "max_pages", "max_bytes", "max_image_bytes"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.render) is not bool:
            raise ValueError("render must be a bool")

    def parse(self, path: str | Path) -> DocumentInput:
        source = Path(path)
        with source.open("rb") as stream:
            data = stream.read(self.max_bytes + 1)
        return self.parse_bytes(data, doc_id=source.stem, source_path=str(source))

    def parse_bytes(self, data: bytes, *, doc_id: str = "document",
                    source_path: str = "") -> DocumentInput:
        if not data or len(data) > self.max_bytes:
            raise ValueError("PDF empty or exceeds max_bytes")
        try:
            import pypdfium2 as pdfium
            if self.render:
                import PIL.Image  # noqa: F401
        except ImportError as exc:
            raise ParserRequiredError("Install PDF support with pip install 'verity[pdf]'") from exc

        pages = []
        total = 0
        with _LOCK:
            try:
                pdf = pdfium.PdfDocument(data)
            except pdfium.PdfiumError as exc:
                raise ValueError("Cannot open PDF. Check format and encryption.") from exc
            try:
                if not 1 <= len(pdf) <= self.max_pages:
                    raise ValueError("PDF empty or exceeds max_pages")
                for index in range(len(pdf)):
                    page = pdf[index]
                    try:
                        text_page = page.get_textpage()
                        try:
                            text = text_page.get_text_bounded()
                        finally:
                            text_page.close()
                        jpeg = self._render(page) if self.render else None
                        total += len(jpeg or b"")
                        if total > self.max_image_bytes:
                            raise ValueError("PDF exceeds max_image_bytes. Lower dpi or split it.")
                        pages.append(Page(number=index + 1, text=text, jpeg=jpeg))
                    finally:
                        page.close()
            finally:
                pdf.close()
        return DocumentInput(doc_id=doc_id, pages=pages, source_path=source_path,
                             metadata={"format": "pdf"})

    def _render(self, page) -> bytes:
        size = page.get_size()
        if not all(math.isfinite(v) and v > 0 for v in size):
            raise ValueError("Invalid PDF page dimensions")
        scale = min(self.dpi / 72, self.max_edge / max(size))
        bitmap = page.render(scale=scale)
        try:
            with bitmap.to_pil() as image, image.convert("RGB") as rgb:
                buffer = BytesIO()
                rgb.save(buffer, "JPEG", quality=90)
                return buffer.getvalue()
        finally:
            bitmap.close()

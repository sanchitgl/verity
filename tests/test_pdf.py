"""Synthetic PDF fixtures and a recording HTTP transport. No live model."""
import base64
import json
import sys
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verity import (Contract, DocumentInput, Model, OpenAICompatibleProvider,
                    PdfParser, Workflow, WorkflowError, load_document)

try:
    import pypdfium2
    from PIL import Image
except ImportError:
    pypdfium2 = None


def pdf_bytes():
    """Two text pages with distinct content using standard Helvetica."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R 6 0 R] /Count 2 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for title, stream in [(b"INVOICE", 5), (b"Code A123", 7)]:
        objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
                       b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % stream)
        content = b"BT /F1 16 Tf 20 100 Td (" + title + b") Tj ET"
        objects.append(b"<< /Length %d >>\nstream\n" % len(content) +
                       content + b"\nendstream")
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % number + obj + b"\nendobj\n"
    start = len(pdf)
    pdf += b"xref\n0 8\n0000000000 65535 f \n"
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return pdf + b"trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % start


def scan():
    image = Image.new("RGB", (100, 70), "white")
    image.paste("black", (20, 20, 60, 40))
    buffer = BytesIO()
    image.save(buffer, "PDF")
    return PdfParser().parse_bytes(buffer.getvalue())


class Invoice(Contract):
    code: str


def workflow(records, page=2, retry=False):
    answers = [{"document_class": "invoice", "confidence": .98},
               {"fields": {"code": {"value": "A123", "page": page,
                                    "quote": "Code A123", "confidence": .99}}}]
    if retry:
        answers.insert(1, {})

    def transport(url, headers, body, timeout):
        records.append(json.loads(body))
        return {"choices": [{"message": {"content": json.dumps(answers.pop(0))}}]}

    model = Model("ollama/test-vision")
    provider = OpenAICompatibleProvider(model, transport=transport)
    w = Workflow("pdf")
    w.add_document_class("invoice", description="Bill")
    w.add_fields("invoice", Invoice)
    for stage in ("classification", "extraction"):
        w.set_provider(stage, provider)
    w.set_stages(validation=False)
    return w


@unittest.skipUnless(pypdfium2, "install the pdf extra")
class PdfTests(unittest.TestCase):
    def test_load_and_render(self):
        with patch.object(Path, "open", return_value=BytesIO(pdf_bytes())):
            doc = load_document("bill.PDF")
        self.assertEqual(doc.doc_id, "bill")
        self.assertEqual([p.text for p in doc.pages], ["INVOICE", "Code A123"])
        self.assertNotIn("jpeg", doc.model_dump_json())
        for page in doc.pages:
            with Image.open(BytesIO(page.jpeg)) as image:
                self.assertEqual(image.size, (600, 400))
                self.assertLess(image.convert("L").getextrema()[0], 100)

    def test_ordered_image_requests_and_repair(self):
        doc = PdfParser().parse_bytes(pdf_bytes())
        requests = []
        w = workflow(requests, retry=True).set_vision(classification=True, extraction=True)
        result = w.run_one(doc)
        self.assertEqual(result.status, "finalize", result.reasons)
        self.assertEqual(result.model_calls["extraction"], 2)
        self.assertEqual(len(requests), 3)
        for request in requests:
            parts = request["messages"][1]["content"]
            for number in (1, 2):
                self.assertEqual(parts[2 * number - 1]["text"], f"[page {number}]")
                url = parts[2 * number]["image_url"]["url"]
                self.assertTrue(url.startswith("data:image/jpeg;base64,"))
                self.assertEqual(base64.b64decode(url.split(",")[1]),
                                 doc.pages[number - 1].jpeg)
        self.assertNotIn("base64,", result.model_dump_json())
        self.assertTrue(result.documents[0].fields["code"].evidence.verbatim)

    def test_per_stage_opt_in(self):
        doc = PdfParser().parse_bytes(pdf_bytes())
        for classifier, extractor in [(False, False), (True, False), (False, True)]:
            requests = []
            w = workflow(requests).set_vision(classification=classifier, extraction=extractor)
            self.assertEqual(w.run_one(doc).status, "finalize")
            self.assertEqual(["image_url" in json.dumps(r) for r in requests],
                             [classifier, extractor])

    def test_scan_keeps_candidate_for_review(self):
        doc = scan()
        requests = []
        w = workflow(requests, page=1).set_vision(classification=True, extraction=True)
        w.set_stages(evidence_verification=False)
        r = w.run_one(doc)
        self.assertEqual(len(requests), 2)
        self.assertEqual(r.documents[0].fields["code"].value, "A123")
        self.assertEqual(r.status, "human_review")
        self.assertIn("OCR", str(r.reasons))

    def test_scan_classifier_only(self):
        requests = []
        w = workflow(requests).set_stages(extraction=False, evidence_verification=False)
        w.set_vision(classification=True)
        self.assertEqual(w.run_one(scan()).status, "finalize")
        self.assertEqual(len(requests), 1)

    def test_no_silent_fallback(self):
        requests = []
        w = workflow(requests)
        self.assertEqual(w.run_one(scan()).status, "human_review")
        plain = PdfParser(render=False).parse_bytes(pdf_bytes())
        self.assertEqual(w.set_vision(extraction=True).run_one(plain).status, "human_review")
        self.assertFalse(requests)

    def test_budgets_and_bad_file(self):
        for limits in ({"max_pages": 1}, {"max_bytes": 10}, {"max_image_bytes": 10}):
            with self.assertRaises(ValueError):
                PdfParser(**limits).parse_bytes(pdf_bytes())
        with self.assertRaises(ValueError):
            PdfParser().parse_bytes(b"invalid")
        with self.assertRaises(ValueError):
            PdfParser(dpi=-1)
        doc = PdfParser(max_edge=150).parse_bytes(pdf_bytes())
        self.assertEqual(Image.open(BytesIO(doc.pages[0].jpeg)).width, 150)

    def test_real_model_config_with_stub_endpoint(self):
        requests = []

        def transport(url, headers, body, timeout):
            self.assertTrue(url.endswith("/v1/chat/completions"))
            request = json.loads(body)
            requests.append(request)
            content = ({"document_class": "invoice", "confidence": .96, "rationale": "bill"}
                       if len(requests) == 1 else
                       {"fields": {"code": {"value": "A123", "quote": "Code A123",
                                            "page": 2, "confidence": .99}}})
            return {"choices": [{"message": {"content": json.dumps(content)}}]}

        w = Workflow("local_pdf")
        w.add_document_class("invoice", description="Invoice")
        w.add_fields("invoice", Invoice)
        w.set_stages(validation=False)
        for stage in ("classification", "extraction"):
            w.set_model(stage, Model("ollama/gemma3:4b"))
        w.set_vision(classification=True, extraction=True)
        with patch("verity.providers._urllib_transport", transport):
            result = w.run_one(PdfParser().parse_bytes(pdf_bytes()))
        self.assertEqual(result.status, "finalize", result.reasons)
        for request in requests:
            self.assertEqual(request["response_format"]["type"], "json_schema")
            self.assertEqual(request["model"], "gemma3:4b")
            self.assertIn("image_url", json.dumps(request))

    def test_wrong_page_fails(self):
        w = workflow([], page=1).set_vision(extraction=True)
        result = w.run_one(PdfParser().parse_bytes(pdf_bytes()))
        self.assertEqual(result.status, "human_review")
        self.assertFalse(result.documents[0].fields["code"].evidence.verbatim)


class VisionConfigurationTests(unittest.TestCase):
    def test_missing_extra(self):
        from verity.documents import ParserRequiredError
        with patch.dict(sys.modules, {"pypdfium2": None}):
            with self.assertRaisesRegex(ParserRequiredError, "verity"):
                PdfParser().parse_bytes(pdf_bytes())

    def test_decision_classifier_rejected(self):
        w = workflow([]).set_provider("classification", None)
        w.set_model("classification", Model("jev-1.16.0"))
        with self.assertRaises(WorkflowError):
            w.set_vision(classification=True).validate()

    def test_text_stays_text(self):
        requests = []
        w = workflow(requests).set_vision(classification=True, extraction=True)
        w.run_one(DocumentInput.from_pages(["INVOICE", "Code A123"]))
        self.assertNotIn("image_url", json.dumps(requests))

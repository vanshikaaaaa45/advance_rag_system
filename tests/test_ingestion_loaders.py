import io
from pathlib import Path

from docx import Document as DocxDocument
from openpyxl import Workbook
import pytest

from backend.ingestion.loaders import MultiSourceLoader


def test_detect_source_type():
    assert MultiSourceLoader.detect_source_type("policy.pdf") == "pdf"
    assert MultiSourceLoader.detect_source_type("guide.DOCX") == "docx"
    assert MultiSourceLoader.detect_source_type("notes.txt") == "txt"
    assert MultiSourceLoader.detect_source_type("readme.md") == "txt"
    assert MultiSourceLoader.detect_source_type("faq.csv") == "csv"
    assert MultiSourceLoader.detect_source_type("metrics.xlsx") == "excel"
    assert MultiSourceLoader.detect_source_type("https://example.com/docs") == "url"
    assert MultiSourceLoader.detect_source_type("https://youtu.be/abc123") == "youtube"

    with pytest.raises(ValueError, match="Unsupported"):
        MultiSourceLoader.detect_source_type("archive.zip")


def test_load_txt_and_markdown_bytes():
    loader = MultiSourceLoader()
    raw = b"# Policy Header\n\nAll services require TLS 1.3 and structured logs.\n\n\nEnd."
    docs = loader.load(raw, source_type="auto", filename="security.md")

    assert len(docs) == 1
    assert "TLS 1.3" in docs[0].page_content
    assert docs[0].metadata["source"] == "security.md"
    assert docs[0].metadata["source_type"] == "txt"
    assert docs[0].metadata["file_ext"] == ".md"


def test_load_docx_with_headings_and_tables():
    doc = DocxDocument()
    doc.add_heading("Incident Response", level=1)
    doc.add_paragraph("Escalate Sev-1 incidents within 15 minutes to the on-call lead.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Severity"
    table.cell(0, 1).text = "SLA"
    table.cell(1, 0).text = "Sev-1"
    table.cell(1, 1).text = "15 mins"

    buf = io.BytesIO()
    doc.save(buf)

    loader = MultiSourceLoader()
    docs = loader.load(buf.getvalue(), source_type="auto", filename="runbook.docx")

    assert len(docs) == 2
    assert docs[0].metadata["section"] == "Incident Response"
    assert "Escalate Sev-1" in docs[0].page_content
    assert docs[1].metadata["section"] == "Table 1"
    assert "Sev-1 | 15 mins" in docs[1].page_content
    assert all(d.metadata["source_type"] == "docx" for d in docs)


def test_load_excel_multi_sheet():
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Services"
    ws1.append(["Service", "Owner", "Port"])
    ws1.append(["auth-api", "Platform", 8001])
    ws1.append(["rag-engine", "AI Team", 8000])

    ws2 = wb.create_sheet("Alerts")
    ws2.append(["Metric", "Threshold"])
    ws2.append(["P99 Latency", "2000ms"])

    buf = io.BytesIO()
    wb.save(buf)

    loader = MultiSourceLoader()
    docs = loader.load(buf.getvalue(), source_type="auto", filename="inventory.xlsx")

    assert len(docs) == 2
    assert docs[0].metadata["sheet_name"] == "Services"
    assert "Service: auth-api | Owner: Platform | Port: 8001" in docs[0].page_content
    assert docs[1].metadata["sheet_name"] == "Alerts"
    assert "Metric: P99 Latency | Threshold: 2000ms" in docs[1].page_content
    assert all(d.metadata["source_type"] == "excel" for d in docs)


def test_load_csv_from_path(tmp_path: Path):
    csv_path = tmp_path / "faq.csv"
    csv_path.write_text("question,answer\nWhat is RRF?,Reciprocal Rank Fusion combines ranked lists.\n")

    loader = MultiSourceLoader()
    docs = loader.load(str(csv_path), source_type="auto")

    assert len(docs) == 1
    assert "Reciprocal Rank Fusion" in docs[0].page_content
    assert docs[0].metadata["source_type"] == "csv"


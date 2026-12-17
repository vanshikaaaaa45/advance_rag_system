"""
loaders.py — Multi-source document loaders.

Supports:
- PDF (.pdf)
- Word (.docx)
- Plain text & Markdown (.txt, .md)
- CSV (.csv)
- Excel (.xlsx, .xlsm)
- Web URLs & YouTube transcripts
"""

from contextlib import contextmanager
import io
import os
from pathlib import Path
import re
import tempfile
from typing import Iterator, Union

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from langchain.schema import Document
from langchain_community.document_loaders import (
    CSVLoader,
    PyPDFLoader,
    YoutubeLoader,
)
from loguru import logger
from openpyxl import load_workbook

from urllib.parse import urlparse

from backend.security import SSRFError, is_read_only_demo, safe_fetch_url, validate_safe_url

_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}


EXTENSION_TYPE_MAP: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "txt",
    ".markdown": "txt",
    ".csv": "csv",
    ".xlsx": "excel",
    ".xlsm": "excel",
}

SUPPORTED_FILE_EXTENSIONS: tuple[str, ...] = tuple(EXTENSION_TYPE_MAP.keys())


class MultiSourceLoader:
    """Unified loader that detects input type and routes to the right loader."""

    @staticmethod
    def detect_source_type(source: str) -> str:
        """Detect source type from a filename, path, or URL."""
        source_lower = source.strip().lower()
        if source_lower.startswith(("http://", "https://")):
            host = (urlparse(source_lower).hostname or "").rstrip(".")
            if host in _YOUTUBE_HOSTS:
                return "youtube"
            return "url"

        ext = Path(source_lower).suffix
        if ext in EXTENSION_TYPE_MAP:
            return EXTENSION_TYPE_MAP[ext]

        raise ValueError(
            f"Unsupported file or source type '{source}'. "
            f"Supported extensions: {', '.join(SUPPORTED_FILE_EXTENSIONS)}"
        )

    @contextmanager
    def _temp_file_from_bytes(self, data: bytes, suffix: str) -> Iterator[str]:
        """Write uploaded bytes to a temporary file and always clean up."""
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            yield tmp_path
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def load(
        self,
        source: Union[str, bytes],
        source_type: str = "auto",
        filename: str = "",
    ) -> list[Document]:
        """Load documents from a path, URL, or raw uploaded bytes."""
        if source_type == "auto":
            target = filename if isinstance(source, bytes) else str(source)
            source_type = self.detect_source_type(target)

        logger.info(f"Loading source type: {source_type}")

        handlers = {
            "youtube": lambda: self._load_youtube(str(source)),
            "url": lambda: self._load_url(str(source)),
            "pdf": lambda: self._load_pdf(source, filename),
            "docx": lambda: self._load_docx(source, filename),
            "txt": lambda: self._load_txt(source, filename),
            "csv": lambda: self._load_csv(source, filename),
            "excel": lambda: self._load_excel(source, filename),
        }

        handler = handlers.get(source_type)
        if handler is None:
            raise ValueError(f"Unsupported source type: {source_type}")
        return handler()

    def _enrich_metadata(
        self,
        docs: list[Document],
        source_name: str,
        source_type: str,
        file_ext: str = "",
    ) -> list[Document]:
        for doc in docs:
            doc.metadata["source"] = source_name
            doc.metadata["source_type"] = source_type
            if file_ext:
                doc.metadata["file_ext"] = file_ext
        return docs

    def _load_youtube(self, url: str) -> list[Document]:
        if is_read_only_demo():
            raise SSRFError(
                "YouTube ingestion is disabled in READ_ONLY_DEMO mode because "
                "third-party transcript loaders do not use the SSRF-guarded HTTP transport."
            )
        parsed_host = (urlparse(url.strip().lower()).hostname or "").rstrip(".")
        if parsed_host not in _YOUTUBE_HOSTS:
            raise SSRFError(f"Blocked non-YouTube hostname for YouTube loader: {parsed_host}")
        safe_url = validate_safe_url(url)
        logger.info(f"Loading YouTube transcript: {safe_url}")
        loader = YoutubeLoader.from_youtube_url(
            safe_url,
            add_video_info=True,
            language=["en"],
        )
        docs = loader.load()
        self._enrich_metadata(docs, safe_url, "youtube")
        logger.info(f"YouTube: loaded {len(docs)} transcript chunks")
        return docs

    def _load_url(self, url: str) -> list[Document]:
        logger.info(f"Loading URL (SSRF-guarded): {url}")
        final_url, body_bytes, _content_type = safe_fetch_url(url)
        html_text = body_bytes.decode("utf-8", errors="replace")
        soup = BeautifulSoup(html_text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        cleaned = self._clean_text(soup.get_text(separator="\n"))
        docs = [Document(page_content=cleaned, metadata={})] if cleaned else []
        self._enrich_metadata(docs, final_url, "url")
        logger.info(f"URL: loaded {len(docs)} documents")
        return docs

    def _load_pdf(self, source: Union[str, bytes], filename: str = "") -> list[Document]:
        source_name = filename or str(source)
        if isinstance(source, bytes):
            with self._temp_file_from_bytes(source, ".pdf") as tmp_path:
                docs = PyPDFLoader(tmp_path).load()
        else:
            docs = PyPDFLoader(str(source)).load()

        for doc in docs:
            doc.page_content = self._clean_text(doc.page_content)
        self._enrich_metadata(docs, source_name, "pdf", ".pdf")
        docs = [d for d in docs if len(d.page_content.strip()) > 20]
        logger.info(f"PDF: loaded {len(docs)} non-empty pages")
        return docs

    def _load_docx(self, source: Union[str, bytes], filename: str = "") -> list[Document]:
        source_name = filename or str(source)
        if isinstance(source, bytes):
            docx_obj = DocxDocument(io.BytesIO(source))
        else:
            docx_obj = DocxDocument(str(source))

        sections: list[tuple[str, list[str]]] = []
        current_section = "Document Body"
        current_lines: list[str] = []

        for para in docx_obj.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if style_name.startswith("heading"):
                if current_lines:
                    sections.append((current_section, current_lines))
                    current_lines = []
                current_section = text
            else:
                current_lines.append(text)

        if current_lines:
            sections.append((current_section, current_lines))

        for table_idx, table in enumerate(docx_obj.tables, start=1):
            row_lines = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    row_lines.append(" | ".join(cells))
            if row_lines:
                sections.append((f"Table {table_idx}", row_lines))

        docs: list[Document] = []
        for section_name, lines in sections:
            content = self._clean_text("\n".join(lines))
            if content:
                docs.append(
                    Document(
                        page_content=content,
                        metadata={"section": section_name},
                    )
                )

        self._enrich_metadata(docs, source_name, "docx", ".docx")
        logger.info(f"DOCX: loaded {len(docs)} sections from {source_name}")
        return docs

    def _load_txt(self, source: Union[str, bytes], filename: str = "") -> list[Document]:
        source_name = filename or str(source)
        file_ext = Path(source_name).suffix.lower() or ".txt"
        if isinstance(source, bytes):
            raw_text = source.decode("utf-8", errors="replace")
        else:
            raw_text = Path(str(source)).read_text(encoding="utf-8", errors="replace")

        cleaned = self._clean_text(raw_text)
        if not cleaned:
            return []

        docs = [Document(page_content=cleaned, metadata={})]
        self._enrich_metadata(docs, source_name, "txt", file_ext)
        logger.info(f"TXT: loaded {len(cleaned)} chars from {source_name}")
        return docs

    def _load_csv(self, source: Union[str, bytes], filename: str = "") -> list[Document]:
        source_name = filename or str(source)
        if isinstance(source, bytes):
            with self._temp_file_from_bytes(source, ".csv") as tmp_path:
                docs = CSVLoader(tmp_path).load()
        else:
            docs = CSVLoader(str(source)).load()

        self._enrich_metadata(docs, source_name, "csv", ".csv")
        logger.info(f"CSV: loaded {len(docs)} rows as documents")
        return docs

    def _load_excel(self, source: Union[str, bytes], filename: str = "") -> list[Document]:
        source_name = filename or str(source)
        file_ext = Path(source_name).suffix.lower() or ".xlsx"
        if isinstance(source, bytes):
            workbook = load_workbook(io.BytesIO(source), data_only=True, read_only=True)
        else:
            workbook = load_workbook(str(source), data_only=True, read_only=True)

        docs: list[Document] = []
        try:
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                rows_iter = sheet.iter_rows(values_only=True)
                raw_headers = next(rows_iter, None)
                if raw_headers is None:
                    continue

                headers = [
                    str(h).strip() if h is not None and str(h).strip() else f"col_{idx + 1}"
                    for idx, h in enumerate(raw_headers)
                ]

                row_blocks: list[str] = []
                for row_num, row in enumerate(rows_iter, start=2):
                    if not row or all(cell is None or str(cell).strip() == "" for cell in row):
                        continue
                    pairs = [
                        f"{header}: {str(val).strip()}"
                        for header, val in zip(headers, row)
                        if val is not None and str(val).strip() != ""
                    ]
                    if pairs:
                        row_blocks.append(f"Row {row_num} | " + " | ".join(pairs))

                # Group rows into manageable sheet documents so context stays structured
                batch_size = 20
                for start_idx in range(0, len(row_blocks), batch_size):
                    batch = row_blocks[start_idx : start_idx + batch_size]
                    content = f"Sheet: {sheet_name}\n" + "\n".join(batch)
                    docs.append(
                        Document(
                            page_content=content,
                            metadata={"sheet_name": sheet_name},
                        )
                    )
        finally:
            workbook.close()

        self._enrich_metadata(docs, source_name, "excel", file_ext)
        logger.info(f"Excel: loaded {len(docs)} sheet blocks from {source_name}")
        return docs

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

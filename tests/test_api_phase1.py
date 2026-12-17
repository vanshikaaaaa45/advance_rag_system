from fastapi.testclient import TestClient

from backend.api import routes
from backend.api.main import app
from backend.ingestion.chunker import DocumentChunker
from backend.ingestion.loaders import MultiSourceLoader


class FakeStore:
    def __init__(self):
        self.chunks = []

    def add_documents(self, chunks):
        self.chunks.extend(chunks)
        return len(chunks)

    def list_sources(self):
        by_source = {}
        for chunk in self.chunks:
            src = chunk.metadata["source"]
            entry = by_source.setdefault(
                src,
                {
                    "source": src,
                    "doc_id": chunk.metadata.get("doc_id", ""),
                    "source_type": chunk.metadata.get("source_type", ""),
                    "chunk_count": 0,
                },
            )
            entry["chunk_count"] += 1
        return list(by_source.values())

    def delete_source(self, source_name):
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.metadata["source"] != source_name]
        return before - len(self.chunks)

    def delete_collection(self):
        self.chunks.clear()


def test_health_endpoint_loads_without_blocking():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_ingest_txt_sources_and_delete(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")
    monkeypatch.setenv("READ_ONLY_DEMO", "false")
    headers = {"X-API-Key": "test-admin-key"}
    fake_store = FakeStore()

    class FakePipeline:
        def __init__(self):
            self.loader = MultiSourceLoader()
            self.chunker = DocumentChunker()
            self.store = fake_store

        def ingest_file(self, file_bytes, filename):
            try:
                source_type = self.loader.detect_source_type(filename)
                docs = self.loader.load(file_bytes, source_type=source_type, filename=filename)
                chunks = self.chunker.chunk(docs)
                count = self.store.add_documents(chunks)
                return {"success": True, "source": filename, "docs_loaded": len(docs), "chunks_created": count}
            except Exception as e:
                return {"success": False, "source": filename, "error": str(e)}

        def list_sources(self):
            return self.store.list_sources()

        def delete_source(self, source_name):
            return self.store.delete_source(source_name)

        def ingest_directory(self, directory=None):
            return {"success": True, "files_loaded": 2, "total_chunks_created": 4, "results": []}

    monkeypatch.setattr(routes, "get_pipeline", lambda: FakePipeline())
    client = TestClient(app)

    upload = client.post(
        "/api/v1/ingest/file",
        headers=headers,
        files={"file": ("notes.txt", b"FastAPI and LangGraph power this RAG pipeline.", "text/plain")},
    )
    assert upload.status_code == 200
    assert upload.json()["chunks_created"] == 1

    bad_upload = client.post(
        "/api/v1/ingest/file",
        headers=headers,
        files={"file": ("malware.exe", b"binary", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    sources = client.get("/api/v1/sources")
    assert sources.status_code == 200
    assert len(sources.json()["sources"]) == 1
    assert sources.json()["sources"][0]["source"] == "notes.txt"

    deleted = client.delete("/api/v1/sources/notes.txt", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["deleted_chunks"] == 1

    batch = client.post(
        "/api/v1/ingest/files",
        headers=headers,
        files=[
            ("files", ("doc1.txt", b"Batch document one with valid text content.", "text/plain")),
            ("files", ("doc2.md", b"# Batch Two\nMarkdown document content for RAG.", "text/markdown")),
        ],
    )
    assert batch.status_code == 200
    assert batch.json()["files_total"] == 2
    assert batch.json()["files_succeeded"] == 2
    assert batch.json()["total_chunks_created"] == 2

    samples = client.post("/api/v1/ingest/samples", headers=headers)
    assert samples.status_code == 200
    assert samples.json()["files_loaded"] == 2


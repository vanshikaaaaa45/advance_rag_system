from langchain.schema import Document

from backend.ingestion.chunker import DocumentChunker


def test_chunker_preserves_normalized_metadata():
    chunker = DocumentChunker(chunk_size=120, chunk_overlap=20)
    docs = [
        Document(
            page_content=(
                "Section one explains hybrid retrieval combining dense embeddings "
                "and BM25 keyword search. "
                "Section two explains cross-encoder reranking over the top fused candidates."
            ),
            metadata={"source": "architecture.docx", "source_type": "docx", "section": "Retrieval"},
        )
    ]

    chunks = chunker.chunk(docs)

    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.metadata["doc_id"]
        assert chunk.metadata["chunk_id"]
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["chunk_total"] == len(chunks)
        assert chunk.metadata["char_count"] == len(chunk.page_content)
        assert chunk.metadata["word_count"] == len(chunk.page_content.split())
        assert chunk.metadata["source"] == "architecture.docx"
        assert chunk.metadata["source_type"] == "docx"
        assert chunk.metadata["section"] == "Retrieval"
        assert "ingested_at" in chunk.metadata


def test_chunker_keeps_identical_text_from_different_sources():
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
    shared_text = "Confidential internal engineering document. Follow standard escalation."
    docs = [
        Document(page_content=shared_text, metadata={"source": "doc_a.txt", "source_type": "txt"}),
        Document(page_content=shared_text, metadata={"source": "doc_b.txt", "source_type": "txt"}),
    ]

    chunks = chunker.chunk(docs)

    assert len(chunks) == 2
    assert chunks[0].metadata["chunk_id"] != chunks[1].metadata["chunk_id"]
    assert {c.metadata["source"] for c in chunks} == {"doc_a.txt", "doc_b.txt"}


def test_chunker_deduplicates_same_source_same_chunk():
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
    doc = Document(
        page_content="Repeated policy rule for production APIs and logging.",
        metadata={"source": "policy.txt", "source_type": "txt"},
    )

    chunks = chunker.chunk([doc, doc])
    assert len(chunks) == 1


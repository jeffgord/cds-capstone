"""Build LangChain Document objects from Project Gutenberg book JSON records.

Creates a summary document per book, optional front/back/reference section
documents (`introduction`, `conclusion`, `toc`, and `index`) when
`include_sections=True`, and context-prefixed excerpt (`passage`) and
optional `full_text_chunk` documents from `data_dir` for FAISS indexing.
"""

import json
import re
from pathlib import Path

from embedding.preprocess import format_book
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from transformers import AutoTokenizer

MODEL_NAME = "BAAI/bge-base-en-v1.5"

def _clean_index_terms(raw_terms: list[str] | None) -> list[str]:
    if not raw_terms:
        return []
    cleaned: list[str] = []
    for term in raw_terms:
        t = term.strip()
        if not t or t.startswith("("):
            continue
        # Remove empty trailing parentheses like "Allen, Brierly ()"
        t = re.sub(r"\s*\(\)\s*$", "", t).strip()
        if t:
            cleaned.append(t)
    return cleaned

def _build_header(book: dict) -> str:
    title = book.get("title") or ""
    subjects = "; ".join(book.get("subjects") or [])
    return f"Title: {title}" + (f" | Subjects: {subjects}" if subjects else "")

def _build_base_meta(book: dict) -> dict:
    return {
        "gutenberg_id": book.get("gutenberg_id"),
        "title": book.get("title") or "",
        "language": book.get("language") or "",
        "locc": book.get("locc") or [],
        "url": book.get("url") or "",
    }

def _budgeted_chunks(text: str, prefix_builder, tokenizer, chunk_tokens: int, chunk_overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    if tokenizer is None:
        return [f"{prefix_builder(1, 1)}{cleaned}"]

    max_model_tokens = getattr(tokenizer, "model_max_length", 512)
    if not isinstance(max_model_tokens, int) or max_model_tokens <= 0 or max_model_tokens > 100_000:
        max_model_tokens = 512
    budget = max_model_tokens - 2

    single_prefix = prefix_builder(1, 1)
    single_tokens = len(
        tokenizer.encode(f"{single_prefix}{cleaned}", add_special_tokens=False)
    )
    if single_tokens <= budget:
        return [f"{single_prefix}{cleaned}"]

    def _split_for_total(est_total: int) -> list[str]:
        safe_total = max(1, est_total)
        sample_prefix = prefix_builder(safe_total, safe_total)
        prefix_tokens = len(tokenizer.encode(sample_prefix, add_special_tokens=False))
        per_chunk_size = max(128, min(chunk_tokens, budget - prefix_tokens))
        splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer,
            chunk_size=per_chunk_size,
            chunk_overlap=min(chunk_overlap, per_chunk_size // 4),
        )
        return [c.strip() for c in splitter.split_text(cleaned) if c.strip()]

    chunks = _split_for_total(est_total=10)
    if len(chunks) != 10:
        chunks = _split_for_total(est_total=max(1, len(chunks)))

    total_chunks = len(chunks)
    return [
        f"{prefix_builder(i + 1, total_chunks)}{chunk}"
        for i, chunk in enumerate(chunks)
    ]

def _build_section_documents(book: dict, header: str, base_meta: dict, tokenizer=None, chunk_tokens: int = 350, chunk_overlap: int = 50) -> list[Document]:
    section_docs: list[Document] = []

    sources = [
        ("introduction", "Introduction", (book.get("introduction") or "").strip()),
        ("conclusion", "Conclusion", (book.get("conclusion") or "").strip()),
        (
            "toc",
            "Table of Contents",
            " ; ".join(
                item.strip()
                for item in (book.get("table_of_contents") or [])
                if item and item.strip()
            ),
        ),
        (
            "index",
            "Index Terms",
            " ; ".join(_clean_index_terms(book.get("index_terms") or [])),
        ),
    ]

    for doc_type, label, raw_text in sources:
        if not raw_text:
            continue
        formatted_chunks = _budgeted_chunks(
            text=raw_text,
            prefix_builder=lambda idx, total, lbl=label: f"{header} | {lbl} ({idx}/{total}): ",
            tokenizer=tokenizer,
            chunk_tokens=chunk_tokens,
            chunk_overlap=chunk_overlap,
        )
        total_chunks = len(formatted_chunks)
        for c_idx, page_content in enumerate(formatted_chunks):
            section_docs.append(
                Document(
                    page_content=page_content,
                    metadata={
                        **base_meta,
                        "doc_type": doc_type,
                        "passage_index": -1,
                        "chunk_index": c_idx,
                        "total_chunks": total_chunks,
                    },
                )
            )

    return section_docs

def build_documents(data_dir: Path, limit: int | None = None, *, model_name: str = MODEL_NAME, include_sections: bool = False, include_full_text: bool = False, chunk_tokens: int = 350, chunk_overlap: int = 50) -> list[Document]:
    book_files = sorted(data_dir.rglob("*.json"))
    if limit is not None:
        book_files = book_files[:limit]

    tokenizer = None
    if include_sections or include_full_text:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    docs: list[Document] = []
    for file_path in book_files:
        with file_path.open("r", encoding="utf-8") as f:
            book = json.load(f)

            base_meta = _build_base_meta(book)
            header = _build_header(book)

            # 1. Main catalog + summary document
            docs.append(
                Document(
                    page_content=format_book(book),
                    metadata={
                        **base_meta,
                        "doc_type": "summary",
                        "passage_index": -1,
                        "chunk_index": -1,
                        "total_chunks": 0,
                    },
                )
            )

            # 2. Optional front/back/reference section documents
            if include_sections:
                docs.extend(
                    _build_section_documents(
                        book=book,
                        header=header,
                        base_meta=base_meta,
                        tokenizer=tokenizer,
                        chunk_tokens=chunk_tokens,
                        chunk_overlap=chunk_overlap,
                    )
                )

            # 3. Up to 6 passage documents (with title + subjects header for context)
            for idx, passage in enumerate(book.get("passages") or []):
                if not passage or not passage.strip():
                    continue
                docs.append(
                    Document(
                        page_content=f"{header} | Excerpt: {passage.strip()}",
                        metadata={
                            **base_meta,
                            "doc_type": "passage",
                            "passage_index": idx,
                            "chunk_index": -1,
                            "total_chunks": 0
                        },
                    )
                )

            # 4. Full-text chunks (when present in enriched JSON)
            full_text = (book.get("full_text") or "").strip()
            if include_full_text and full_text:
                formatted_chunks = _budgeted_chunks(
                    text=full_text,
                    prefix_builder=lambda idx, total: f"{header} | Chunk {idx}/{total}: ",
                    tokenizer=tokenizer,
                    chunk_tokens=chunk_tokens,
                    chunk_overlap=chunk_overlap,
                )
                total_chunks = len(formatted_chunks)
                for c_idx, page_content in enumerate(formatted_chunks):
                    docs.append(
                        Document(
                            page_content=page_content,
                            metadata={
                                **base_meta,
                                "doc_type": "full_text_chunk",
                                "passage_index": -1,
                                "chunk_index": c_idx,
                                "total_chunks": total_chunks,
                            },
                        )
                    )

    return docs
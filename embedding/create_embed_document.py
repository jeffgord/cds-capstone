"""Build LangChain Document objects from Project Gutenberg book JSON records.

Creates a summary document per book, optional front/back/reference section
documents (`introduction`, `conclusion`, `toc`, and `index`) when
`include_sections=True`, and context-prefixed excerpt (`passage`) documents
from `data_dir` for FAISS indexing.
"""

import json
import re
from pathlib import Path
from embedding.preprocess import format_book
from langchain_core.documents import Document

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
    title = book.get("title", "")
    subjects = "; ".join(book.get("subjects") or [])
    return f"Title: {title}" + (f" | Subjects: {subjects}" if subjects else "")

def _build_base_meta(book: dict) -> dict:
    return {
        "gutenberg_id": book.get("gutenberg_id"),
        "title": book.get("title", ""),
        "language": book.get("language", ""),
        "locc": book.get("locc", []),
        "url": book.get("url", ""),
    }

def _build_section_documents(book: dict, header: str, base_meta: dict) -> list[Document]:
    section_docs: list[Document] = []

    intro = (book.get("introduction") or "").strip()
    if intro:
        section_docs.append(
            Document(
                page_content=f"{header} | Introduction: {intro}",
                metadata={**base_meta, "doc_type": "introduction", "passage_index": -1},
            )
        )

    conclusion = (book.get("conclusion") or "").strip()
    if conclusion:
        section_docs.append(
            Document(
                page_content=f"{header} | Conclusion: {conclusion}",
                metadata={**base_meta, "doc_type": "conclusion", "passage_index": -1},
            )
        )

    toc_items = [
        item.strip()
        for item in (book.get("table_of_contents") or [])
        if item and item.strip()
    ]
    if toc_items:
        section_docs.append(
            Document(
                page_content=f"{header} | Table of Contents: {' ; '.join(toc_items)}",
                metadata={**base_meta, "doc_type": "toc", "passage_index": -1},
            )
        )

    index_terms = _clean_index_terms(book.get("index_terms"))
    if index_terms:
        section_docs.append(
            Document(
                page_content=f"{header} | Index Terms: {' ; '.join(index_terms)}",
                metadata={**base_meta, "doc_type": "index", "passage_index": -1},
            )
        )

    return section_docs

def build_documents(data_dir: Path, limit: int | None = None, *, include_sections: bool = False) -> list[Document]:
    book_files = sorted(data_dir.rglob("*.json"))
    if limit is not None:
        book_files = book_files[:limit]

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
                    metadata={**base_meta, "doc_type": "summary", "passage_index": -1},
                )
            )

            # 2. Optional front/back/reference section documents
            if include_sections:
                docs.extend(_build_section_documents(book, header, base_meta))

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
                        },
                    )
                )

    return docs
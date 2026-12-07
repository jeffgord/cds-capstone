"""Build LangChain Document objects from Project Gutenberg book JSON records.

Creates a summary document per book, optional front/back/reference section
documents (`introduction`, `conclusion`, `toc`, and `index`) when
`include_sections=True`, and context-prefixed excerpt (`passage`) and
optional `full_text_chunk` documents from `data_dir` for FAISS indexing.
"""

import json
import os
import re
import time
from pathlib import Path

from embedding.preprocess import format_book
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

MODEL_NAME = "BAAI/bge-base-en-v1.5"
SCRATCH_DIR = Path(os.environ.get("SCRATCH") or f"/scratch/{os.environ.get('USER', 'user')}")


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

def _apply_doc_prefix(docs: list[Document], model_name: str) -> list[Document]:
    if "e5" not in model_name.lower():
        return docs
    for d in docs:
        if not d.page_content.startswith("passage: "):
            d.page_content = f"passage: {d.page_content}"
    return docs


def _save_book_cache(cache_file: Path, book_docs: list[Document]) -> None:
    tmp_file = cache_file.with_suffix(".jsonl.tmp")
    with tmp_file.open("w", encoding="utf-8") as f:
        for d in book_docs:
            f.write(
                json.dumps(
                    {"page_content": d.page_content, "metadata": d.metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )
    tmp_file.replace(cache_file)


def _load_book_cache(cache_file: Path) -> list[Document]:
    book_docs: list[Document] = []
    with cache_file.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                book_docs.append(
                    Document(page_content=row["page_content"], metadata=row["metadata"])
                )
    return book_docs


def _normalize_languages(languages: list[str] | tuple[str, ...] | set[str] | None) -> set[str] | None:
    if not languages:
        return None
    normalized = {lang.strip().lower() for lang in languages if lang and lang.strip()}
    return normalized or None


def _budgeted_chunks(
    text: str,
    prefix_builder,
    tokenizer,
    chunk_tokens: int,
    chunk_overlap: int,
) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []

    if tokenizer is None:
        return [f"{prefix_builder(1, 1)}{cleaned}"]

    max_model_tokens = getattr(tokenizer, "model_max_length", 512)
    if not isinstance(max_model_tokens, int) or max_model_tokens <= 0 or max_model_tokens > 100_000:
        max_model_tokens = 512
    budget = min(max_model_tokens, 512) - 2

    old_max_len = tokenizer.model_max_length
    try:
        tokenizer.model_max_length = 10_000_000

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

        approx_total = max(1, (single_tokens + max(1, chunk_tokens) - 1) // max(1, chunk_tokens))
        chunks = _split_for_total(est_total=approx_total)
        if len(chunks) != approx_total:
            chunks = _split_for_total(est_total=max(1, len(chunks)))

        total_chunks = len(chunks)
        return [
            f"{prefix_builder(i + 1, total_chunks)}{chunk}"
            for i, chunk in enumerate(chunks)
        ]
    finally:
        tokenizer.model_max_length = old_max_len


def _build_section_documents(
    book: dict,
    header: str,
    base_meta: dict,
    tokenizer=None,
    chunk_tokens: int = 350,
    chunk_overlap: int = 50,
) -> list[Document]:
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


def build_documents(
    data_dir: Path,
    limit: int | None = None,
    *,
    model_name: str = MODEL_NAME,
    include_sections: bool = False,
    include_full_text: bool = False,
    chunk_tokens: int = 350,
    chunk_overlap: int = 50,
    languages: list[str] | tuple[str, ...] | set[str] | None = None,
) -> list[Document]:
    book_files = sorted(data_dir.rglob("*.json"))
    if limit is not None:
        book_files = book_files[:limit]

    allowed_langs = _normalize_languages(languages)
    lang_tag = "-".join(sorted(allowed_langs)) if allowed_langs else "all"

    tokenizer = None
    if include_sections or include_full_text:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    model_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name)
    variant_tag = f"{model_tag}_s{int(include_sections)}_f{int(include_full_text)}_t{chunk_tokens}_o{chunk_overlap}_l{lang_tag}"
    cache_dir = SCRATCH_DIR / "_doc_cache" / variant_tag
    cache_dir.mkdir(parents=True, exist_ok=True)

    docs: list[Document] = []
    t0 = time.time()
    total_books = len(book_files)

    for b_idx, file_path in enumerate(book_files, start=1):
        cache_file = cache_dir / f"{file_path.stem}.jsonl"
        if cache_file.is_file():
            docs.extend(_load_book_cache(cache_file))
        else:
            with file_path.open("r", encoding="utf-8") as f:
                book = json.load(f)

            book_lang = (book.get("language") or "").strip().lower()
            if allowed_langs is not None and book_lang not in allowed_langs:
                _save_book_cache(cache_file, [])
                if b_idx % 50 == 0 or b_idx == total_books:
                    print(
                        f"[build_documents] Processed {b_idx}/{total_books} books | {len(docs)} docs so far ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                continue

            book_docs: list[Document] = []
            base_meta = _build_base_meta(book)
            header = _build_header(book)

            # 1. Main catalog + summary document
            book_docs.append(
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
                book_docs.extend(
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
                book_docs.append(
                    Document(
                        page_content=f"{header} | Excerpt: {passage.strip()}",
                        metadata={
                            **base_meta,
                            "doc_type": "passage",
                            "passage_index": idx,
                            "chunk_index": -1,
                            "total_chunks": 0,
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
                    book_docs.append(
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

            book_docs = _apply_doc_prefix(book_docs, model_name)
            _save_book_cache(cache_file, book_docs)
            docs.extend(book_docs)

        if b_idx % 50 == 0 or b_idx == total_books:
            print(
                f"[build_documents] Processed {b_idx}/{total_books} books | {len(docs)} docs so far ({time.time() - t0:.1f}s)",
                flush=True,
            )

    return docs
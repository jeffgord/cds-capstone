"""Result feedback: is this result a good match for the search? A thumbs up, or a thumbs down with a main
reason (a fixed code, so relevance misses can be told apart from complaints about the book itself) and an
optional comment.

Each vote is one JSON line appended to a file (data/feedback.jsonl by default, FEEDBACK_PATH to change it).
A file rather than a database because votes are only ever appended and read back in bulk, as evaluation
data. Nothing about the person is stored: no IP, no account, no cookie."""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "feedback.jsonl"
_lock = threading.Lock()  # FastAPI runs sync routes in a thread pool; keeps two votes from interleaving


# The main reason for a thumbs down. "other" is where "I just don't like this book" goes, so those votes can
# be left out of relevance labels.
REASONS = ("off_topic", "too_broad", "too_narrow", "wrong_language", "wrong_period", "wrong_details", "other")


class Vote(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    gutenberg_id: int
    vote: Literal["up", "down"]
    reason_code: Literal[REASONS] | None = None
    reason: str = Field("", max_length=1000)
    why_opened: bool = False  # did they open "Why this book" before voting
    rank: int | None = Field(None, ge=1)
    score: float | None = None
    language: str | None = Field(None, max_length=10)


def feedback_path() -> Path:
    return Path(os.getenv("FEEDBACK_PATH") or DEFAULT_PATH)


def record(vote: Vote, model: str | None, path: Path) -> dict:
    """Appends one vote and returns what was written. A reason only counts on a down vote."""
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model,
             **vote.model_dump(), "query": " ".join(vote.query.split())}
    if vote.vote == "up":
        entry["reason_code"], entry["reason"] = None, ""
    entry["reason"] = entry["reason"].strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry

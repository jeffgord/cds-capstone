"""Checks whether the subject headings the LLMs wrote exist in the Library of Congress authority files.

A main heading ("Africa, Southern") counts as real if id.loc.gov knows it as a subject heading (LCSH) or
a name (people, places and bodies used as subjects, e.g. "Livingstone, David, 1813-1873"). Full headings
with subdivisions are also looked up, but catalogers build many valid strings that are never stored as
one record, so for full headings this is a lower bound.

Run: python -m metadata.validity   (cached in metadata/cache/lc_labels.json; 6 parallel lookups, ~12 per second)
"""
import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import requests

from metadata.data import CACHE

OUT = CACHE / "lc_labels.json"
LABEL = "https://id.loc.gov/authorities/{}/label/{}"


def exists(heading: str) -> bool:
    """True if LC has an authority record with exactly this label (it answers with a redirect)."""
    label = heading.replace(" -- ", "--")
    for vocab in ("subjects", "names"):
        for wait in (2, 10, None):
            try:
                r = requests.head(LABEL.format(vocab, urllib.parse.quote(label)), allow_redirects=False, timeout=30)
                if r.status_code in (301, 302, 303):
                    return True
                if r.status_code == 404:
                    break
            except requests.RequestException:
                pass
            if wait is None:
                break
            time.sleep(wait)
    return False


def llm_headings() -> set[str]:
    """Every full heading and main heading any LLM wrote."""
    out = set()
    for path in (CACHE / "llm").glob("*/*/*.json"):
        for h in (json.loads(path.read_text()).get("answer") or {}).get("lcsh") or []:
            if isinstance(h, str) and h.strip():
                out |= {h.strip(), h.split("--")[0].strip()}
    return out


def main() -> None:
    known = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = sorted(llm_headings() - set(known))
    print(len(todo), "headings to look up")

    def one(h):
        time.sleep(0.25)
        return h, exists(h)

    with ThreadPoolExecutor(6) as pool:
        for n, (h, ok) in enumerate(pool.map(one, todo)):
            known[h] = ok
            if n % 200 == 0:
                OUT.write_text(json.dumps(known, ensure_ascii=False))
                print(n, flush=True)
    OUT.write_text(json.dumps(known, ensure_ascii=False))
    print(sum(known.values()), "of", len(known), "exist")


if __name__ == "__main__":
    main()

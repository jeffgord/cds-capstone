import argparse
import json
import re
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-14B"

DEFAULT_INPUT_FILE = Path("sample_eval/all_queries_multilingual.jsonl")
DEFAULT_OUTPUT_FILE = Path("sample_eval/all_queries_10x10.jsonl")

ALL_SOURCE_LANGS = ["en", "nl", "fr", "de", "fi", "it", "es", "pt", "zh", "el"]

LANG_NAMES = {
    "en": "English",
    "nl": "Dutch",
    "fr": "French",
    "de": "German",
    "fi": "Finnish",
    "it": "Italian",
    "es": "Spanish",
    "pt": "Portuguese",
    "zh": "Chinese",
    "el": "Greek",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate non-English seed queries across languages using Qwen."
    )
    parser.add_argument(
        "--source-lang",
        type=str,
        default=None,
        choices=ALL_SOURCE_LANGS,
        help=(
            "Translate seed queries into this single source_lang (query language). "
            "Omit to run all 9 non-English source languages."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_FILE,
        help="Input seed JSONL path (default: multi_seed_eval.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Output JSONL path (default: non_en_seed_translations.jsonl).",
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def extract_json(text: str, target_langs: list[str]) -> dict[str, str]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in output: {cleaned!r}")
    data = json.loads(match.group(0))
    missing = [
        lang
        for lang in target_langs
        if not isinstance(data.get(lang), str) or not data[lang].strip()
    ]
    if missing:
        raise ValueError(f"Missing or empty languages {missing} in output: {data}")
    return {lang: data[lang].strip() for lang in target_langs}


def translate_query(
    tokenizer,
    model,
    query_text: str,
    orig_lang: str,
    target_langs: list[str],
    retries: int = 3,
) -> dict[str, str]:
    orig_name = LANG_NAMES.get(orig_lang, orig_lang)
    prompt = (
        f"Translate this {orig_name} library search query into all {len(target_langs)} languages: {', '.join(target_langs)}.\n"
        "Rules:\n"
        "- Keep each translation as a natural search query phrase (do not turn noun phrases into full sentences).\n"
        "- Use standard localized names for historical figures/places where appropriate (e.g., Pythagoras -> Pythagore in fr, 毕达哥拉斯 in zh).\n"
        "- Output ONLY valid JSON mapping each language code to its translated query string.\n\n"
        f"Query ({orig_lang}): {query_text}"
    )
    messages = [{"role": "user", "content": prompt}]
    chat_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([chat_text], return_tensors="pt").to(model.device)

    last_err = None
    for attempt in range(1, retries + 1):
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=(attempt > 1),
                temperature=0.3 if attempt > 1 else None,
            )
        reply = tokenizer.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
        try:
            return extract_json(reply, target_langs)
        except Exception as e:
            last_err = e
            print(f"  [Retry {attempt}/{retries}] Parse error: {e}", flush=True)
    raise RuntimeError(
        f"Failed to translate query after {retries} attempts: {query_text!r}"
    ) from last_err


def main() -> None:
    args = parse_args()
    if args.output.resolve() == Path("queries_multilingual.jsonl").resolve():
        raise ValueError("Refusing to write to queries_multilingual.jsonl to protect existing results.")

    selected_source_langs = (
        [args.source_lang.lower().strip()] if args.source_lang else ALL_SOURCE_LANGS
    )
    selected_set = set(selected_source_langs)

    seed_rows = load_rows(args.input)
    if not seed_rows:
        raise FileNotFoundError(f"No seed queries found in {args.input}")

    existing_rows = load_rows(args.output)
    done_pairs: set[tuple[str, str]] = {
        (str(r["query_id"]), str(r["source_lang"]).lower().strip())
        for r in existing_rows
        if "query_id" in r and "source_lang" in r
    }

    pending_by_seed: list[tuple[dict, list[str], bool]] = []
    for row in seed_rows:
        qid = str(row["query_id"])
        orig_lang = str(row["source_lang"]).lower().strip()
        needed_for_row = [
            q_lang
            for q_lang in selected_source_langs
            if q_lang != orig_lang and (qid, q_lang) not in done_pairs
        ]
        include_orig = (orig_lang in selected_set) and ((qid, orig_lang) not in done_pairs)
        if needed_for_row or include_orig:
            pending_by_seed.append((row, needed_for_row, include_orig))

    print(
        f"Selected source_lang(s): {selected_source_langs} | Pending seed queries: {len(pending_by_seed)}",
        flush=True,
    )
    if not pending_by_seed:
        print("Nothing to translate; all requested rows already exist.", flush=True)
        return

    print(f"Loading {MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Opens in append mode ("a"): existing rows stay intact and new rows are added at the end.
    with args.output.open("a", encoding="utf-8") as out_f:
        for idx, (row, langs_to_translate, include_orig) in enumerate(pending_by_seed, start=1):
            qid = str(row["query_id"])
            orig_lang = str(row["source_lang"]).lower().strip()
            book_lang = str(row["target_lang"]).lower().strip()

            translations = (
                translate_query(tokenizer, model, row["query"], orig_lang, langs_to_translate)
                if langs_to_translate
                else {}
            )

            lines_to_write: list[str] = []
            if include_orig:
                lines_to_write.append(
                    json.dumps(
                        {**row, "query_id": qid, "source_lang": orig_lang, "target_lang": book_lang},
                        ensure_ascii=False,
                    )
                )
            for q_lang in langs_to_translate:
                lines_to_write.append(
                    json.dumps(
                        {
                            **row,
                            "query_id": qid,
                            "source_lang": q_lang,
                            "target_lang": book_lang,
                            "query": translations[q_lang],
                        },
                        ensure_ascii=False,
                    )
                )

            if lines_to_write:
                out_f.write("\n".join(lines_to_write) + "\n")
                out_f.flush()
                for q_lang in ([orig_lang] if include_orig else []) + langs_to_translate:
                    done_pairs.add((qid, q_lang))

            if idx % 10 == 0 or idx == len(pending_by_seed):
                print(f"[{idx}/{len(pending_by_seed)}] Done ({time.time() - t0:.1f}s)", flush=True)

    print(f"Finished! Appended to {args.output}", flush=True)


if __name__ == "__main__":
    main()
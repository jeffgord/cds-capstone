"""How much our summaries overlap with Gutenberg's: ROUGE-L and BERTScore, per book.

Both are reported as agreement, not quality: Gutenberg's summaries are machine-made themselves, so a
high score means "says the same as Gutenberg's model", not "is a good summary". ROUGE-L counts the
longest run of shared words; BERTScore matches words by meaning with a language model (roberta-large,
rescaled against a baseline so unrelated texts score near 0). Both summaries are in English.

Run: python -m metadata.summary_overlap   (~5 min; writes metadata/cache/summary_overlap.json)
"""
import json

import numpy as np

from metadata.data import CACHE, Books

SUMMARIES = CACHE / "summaries" / "deepseek_deepseek-v3.2"
OUT = CACHE / "summary_overlap.json"


def main() -> None:
    from bert_score import score as bertscore
    from rouge_score import rouge_scorer

    books = Books()
    ids, ours, theirs = [], [], []
    for i, r in enumerate(books.records):
        path = SUMMARIES / f"{books.ids[i]}.json"
        mine = json.loads(path.read_text()).get("summary") if path.exists() else ""
        if mine and (r.get("description") or "").strip():
            ids.append(int(books.ids[i]))
            ours.append(mine)
            theirs.append(r["description"].strip())
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = [scorer.score(t, o)["rougeL"].fmeasure for o, t in zip(ours, theirs)]
    _, _, f1 = bertscore(ours, theirs, lang="en", rescale_with_baseline=True, batch_size=32, device="mps")
    out = {"ids": ids, "rougeL": rouge, "bertscore_f1": f1.tolist(),
           "words_ours": [len(o.split()) for o in ours], "words_gutenberg": [len(t.split()) for t in theirs]}
    OUT.write_text(json.dumps(out))
    print(f"{len(ids)} books; ROUGE-L {np.mean(rouge):.3f}, BERTScore F1 {float(f1.mean()):.3f}; "
          f"words ours {np.median(out['words_ours'])}, Gutenberg {np.median(out['words_gutenberg'])}")


if __name__ == "__main__":
    main()

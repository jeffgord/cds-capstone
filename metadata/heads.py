"""Non-LLM methods for the three fields, run out-of-fold.

Each method trains on the labelled books of 4 folds and predicts every book in the 5th, so every book
(labelled or not) gets one prediction from a model that never saw it or its author. That also fills the
books that really lack a field. Hyperparameters are fixed up front, not tuned on test books; the only
tuning is logistic regression's C on the embeddings, picked by cross-validation inside the training
folds (TF-IDF uses a fixed C=10).

- baseline:   majority class / training median year / most frequent headings
- author:     year only: death year minus the typical gap (or birth year plus it), learned on train
- author-mid: year only: midpoint of the author's life (the baseline Momen et al. 2025 report)
- tfidf:      character n-grams of the book's text + a linear model, the no-neural floor
- knn:        the 10 most similar training books vote (class, median year, heading scores)
- chou-chu:   headings only: the pipeline of Chou and Chu (2022) on our vectors. The union of the 10
              nearest books' main headings (headings on only one training book dropped), kept only from
              neighbours whose LCC subclass matches the subclass a linear SVM predicts for the book
- knn-snn:    the same vote, with the book graph's best similarity: shared neighbours (how many of two
              books' 20 nearest books they have in common), built over all books from text only
- linear:     logistic regression (class, headings) or ridge regression (year) on the book vector
- mlp:        one hidden layer, dropout, trained full batch
- sage:       GraphSAGE on the 10-nearest-neighbour graph of all books (test books' labels hidden)
- linear+author: year only, ridge on the book vector plus the author's dates

Headings are ranked at two levels: main heading (all methods; trained heads only know the 216 main
headings on 5+ books) and full heading (baseline and knn only: most full headings are on one book).

Run: python -m metadata.heads   (a few minutes per embedding model; writes metadata/cache/pred_*)
"""
import json
from collections import Counter

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn

from metadata.data import CACHE, N_FOLDS, Books, author_dates, book_parts
from metadata.embed import MODELS, book_vectors

K = 10
TOP = 5  # headings kept per book
HIDDEN, EPOCHS, LR, WD = 256, 300, 0.005, 1e-4
SNN = None  # the current embedder's shared-neighbour similarity, set in main()


def knn_index(x: np.ndarray, train: np.ndarray, test: np.ndarray, sim: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
    """The K most similar training books for each test book, and their similarities: cosine of the
    vectors `x`, or rows of a precomputed book-by-book similarity `sim`."""
    s = x[test] @ x[train].T if sim is None else sim[np.ix_(test, train)]
    top = np.argsort(-s, 1)[:, :K]
    return train[top], np.take_along_axis(s, top, 1)


class Net(nn.Module):
    """One hidden layer. With `graph`, GraphSAGE: a book's own features plus its neighbours' mean."""

    def __init__(self, d_in: int, d_out: int, graph: bool):
        super().__init__()
        self.graph = graph
        self.own, self.nb = nn.Linear(d_in, HIDDEN), nn.Linear(d_in, HIDDEN)
        self.out_own, self.out_nb = nn.Linear(HIDDEN, d_out), nn.Linear(HIDDEN, d_out)
        self.drop = nn.Dropout(0.5)

    def forward(self, x, adj):
        x = self.drop(x)
        h = self.own(x) + (self.nb(adj @ x) if self.graph else 0)
        h = self.drop(torch.relu(h))
        return self.out_own(h) + (self.out_nb(adj @ h) if self.graph else 0)


def shared_neighbours(x: np.ndarray, k: int = 20) -> np.ndarray:
    """Jaccard overlap of two books' 20-nearest-neighbour lists, as on the book graph page
    (graph/similarity.py), plus a tiny bit of cosine to break ties."""
    cos = x @ x.T
    np.fill_diagonal(cos, -np.inf)
    b = np.zeros_like(cos, dtype=np.float32)
    np.put_along_axis(b, np.argpartition(-cos, k, 1)[:, :k], 1.0, 1)
    inter = b @ b.T
    np.fill_diagonal(cos, 1)
    return inter / (2 * k - inter) + 1e-3 * cos


def mean_adj(x: np.ndarray) -> torch.Tensor:
    """Row-normalised 10-nearest-neighbour graph over all books (built from text, not labels)."""
    s = x @ x.T
    np.fill_diagonal(s, -np.inf)
    top = np.argpartition(-s, K, 1)[:, :K]
    a = np.zeros_like(s, dtype=np.float32)
    np.put_along_axis(a, top, 1 / K, 1)
    return torch.tensor(a)


def train_net(kind: str, x: np.ndarray, y: np.ndarray, train: np.ndarray, adj: torch.Tensor | None) -> np.ndarray:
    """Full-batch training on the training books; returns outputs for every book.
    kind: "class" (y = labels), "year" (y = years) or "multi" (y = 0/1 matrix)."""
    torch.manual_seed(0)
    d_out = {"class": int(y.max()) + 1, "year": 1, "multi": y.shape[1] if y.ndim == 2 else 1}[kind]
    net = Net(x.shape[1], d_out, adj is not None)
    xt, tr = torch.tensor(x, dtype=torch.float32), torch.tensor(train)
    adj = adj if adj is not None else torch.zeros(1)
    if kind == "year":  # standardise so one learning rate fits
        mu, sd = y[train].mean(), y[train].std()
        yt = torch.tensor((y - mu) / sd, dtype=torch.float32)[:, None]
        loss_fn = nn.HuberLoss()
    else:
        yt = torch.tensor(y, dtype=torch.float32 if kind == "multi" else torch.long)
        loss_fn = nn.BCEWithLogitsLoss() if kind == "multi" else nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    for _ in range(EPOCHS):
        net.train()
        opt.zero_grad()
        loss_fn(net(xt, adj)[tr], yt[tr]).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        out = net(xt, adj).numpy()
    if kind == "year":
        return out[:, 0] * sd + mu
    return torch.softmax(torch.tensor(out), 1).numpy() if kind == "class" else out


def author_features(books: Books) -> np.ndarray:
    """Birth, death and whether each is known."""
    rows = []
    for a in books.author:
        b, d = author_dates(a) if a else (None, None)
        rows.append([b or 0, d or 0, b is not None, d is not None])
    return np.array(rows, dtype=np.float32)


def author_year(books: Books, train: np.ndarray, test: np.ndarray, midpoint: bool) -> np.ndarray:
    """From the author's dates: the life midpoint, or death minus the typical gap learned on train.
    Falls back to the gap rule when only one date is known, then to the training median."""
    f = author_features(books)
    y = books.year.astype(float)
    gap_d = np.median((y - f[:, 1])[train][f[train, 3] == 1])
    gap_b = np.median((y - f[:, 0])[train][f[train, 2] == 1])
    guess = np.where(f[:, 3] == 1, f[:, 1] + gap_d, np.where(f[:, 2] == 1, f[:, 0] + gap_b, np.median(y[train])))
    if midpoint:
        both = (f[:, 2] == 1) & (f[:, 3] == 1)
        guess = np.where(both, (f[:, 0] + f[:, 1]) / 2, guess)
    return guess[test]


def heading_matrix(books: Books, vocab: list[str]) -> np.ndarray:
    """0/1 matrix: does book i have main heading vocab[j]."""
    index = {h: j for j, h in enumerate(vocab)}
    y = np.zeros((len(books.ids), len(vocab)), np.float32)
    for i, hs in enumerate(books.main_headings):
        for h in hs:
            if h in index:
                y[i, index[h]] = 1
    return y


def rank_headings(scores: np.ndarray, vocab: list[str]) -> list[list[str]]:
    return [[vocab[j] for j in np.argsort(-row)[:TOP]] for row in scores]


def knn_headings(lists: list[list[str]], nb: np.ndarray, sim: np.ndarray) -> list[list[str]]:
    """Label transfer: each neighbour's headings, weighted by its similarity."""
    out = []
    for row_nb, row_sim in zip(nb, sim):
        score = Counter()
        for j, s in zip(row_nb, row_sim):
            for h in lists[j]:
                score[h] += s
        out.append([h for h, _ in score.most_common(TOP)])
    return out


def chou_chu(x: np.ndarray, books: Books, train: np.ndarray, test: np.ndarray) -> list[list[str]]:
    """Chou and Chu (2022), steps 2 and 3. Returns each book's candidate set, ranked by how many
    (similarity-weighted) neighbours suggest it, so @k metrics also apply; their own metrics use the set."""
    sub = books.subclass
    fit = train[sub[train] != ""]
    predicted = LinearSVC(C=1.0).fit(x[fit], sub[fit]).predict(x[test])
    seen = Counter(h for i in train for h in books.main_headings[i])
    nb, sim = knn_index(x, train, test)
    out = []
    for row_nb, row_sim, p in zip(nb, sim, predicted):
        score = Counter()
        for j, s in zip(row_nb, row_sim):
            if sub[j] == p:
                for h in books.main_headings[j]:
                    if seen[h] > 1:
                        score[h] += s
        out.append([h for h, _ in score.most_common()])
    return out


def fold_lcc(method, x, books, train, test, adj):
    y = books.lcc
    if method == "baseline":
        return np.tile(np.bincount(y[train], minlength=len(books.classes)) / len(train), (len(test), 1))
    if method in ("knn", "knn-snn"):
        nb, sim = knn_index(x, train, test, SNN if method == "knn-snn" else None)
        return (np.eye(len(books.classes))[y[nb]] * sim[..., None]).sum(1) / sim.sum(1, keepdims=True)
    if method == "tfidf":  # sparse and wide: a fixed C, since inner CV over 50k features takes an hour
        return LogisticRegression(C=10, max_iter=3000).fit(x[train], y[train]).predict_proba(x[test])
    if method == "linear":
        m = LogisticRegressionCV(Cs=[0.1, 1, 10, 100], cv=3, max_iter=3000).fit(x[train], y[train])
        return m.predict_proba(x[test])
    return train_net("class", x, y, train, adj if method == "sage" else None)[test]


def fold_year(method, x, books, train, test, adj):
    y = books.year.astype(float)
    if method == "baseline":
        return np.full(len(test), np.median(y[train]))
    if method in ("author", "author-mid"):
        return author_year(books, train, test, midpoint=method == "author-mid")
    if method in ("knn", "knn-snn"):
        return np.median(y[knn_index(x, train, test, SNN if method == "knn-snn" else None)[0]], 1)
    if method in ("linear", "tfidf", "linear+author"):
        return Ridge(alpha=1.0).fit(x[train], y[train]).predict(x[test])
    return train_net("year", x, y, train, adj if method == "sage" else None)[test]


def fold_headings(method, x, books, train, test, adj) -> dict:
    """Ranked main headings, and full headings where the method can produce them."""
    if method == "baseline":
        main = [h for h, _ in Counter(h for i in train for h in books.main_headings[i]).most_common(TOP)]
        full = [h for h, _ in Counter(h for i in train for h in books.full_headings[i]).most_common(TOP)]
        return {"main": [main] * len(test), "full": [full] * len(test)}
    if method in ("knn", "knn-snn"):
        nb, sim = knn_index(x, train, test, SNN if method == "knn-snn" else None)
        return {"main": knn_headings(books.main_headings, nb, sim), "full": knn_headings(books.full_headings, nb, sim)}
    if method == "chou-chu":
        return {"main": chou_chu(x, books, train, test), "full": None}
    vocab = books.frequent_main
    y = heading_matrix(books, vocab)
    if method in ("linear", "tfidf"):
        scores = np.zeros((len(test), len(vocab)))
        for j in range(len(vocab)):
            if y[train, j].any():
                m = LogisticRegression(C=10, max_iter=2000).fit(x[train], y[train, j])
                scores[:, j] = m.decision_function(x[test])
            else:
                scores[:, j] = -np.inf
    else:
        scores = train_net("multi", x, y, train, adj if method == "sage" else None)[test]
    return {"main": rank_headings(scores, vocab), "full": None}


def run(task: str, method: str, x, books: Books, folds: np.ndarray, adj=None):
    """Out-of-fold predictions for every book. Training uses only labelled books outside the fold."""
    labelled = {"lcc": books.has_lcc, "year": books.has_year, "headings": books.has_headings}[task]
    fn = {"lcc": fold_lcc, "year": fold_year, "headings": fold_headings}[task]
    n = len(books.ids)
    out = {"lcc": np.zeros((n, len(books.classes))), "year": np.zeros(n), "headings": {"main": [None] * n, "full": [None] * n}}[task]
    for k in range(N_FOLDS):
        train = np.flatnonzero(labelled & (folds != k))
        test = np.flatnonzero(folds == k)
        got = fn(method, x, books, train, test, adj)
        if task == "headings":
            for level in ("main", "full"):
                for i, row in zip(test, got[level] or [None] * len(test)):
                    out[level][i] = row
        else:
            out[test] = got
    return out


def save(name: str, pred) -> None:
    if isinstance(pred, dict):
        (CACHE / f"pred_{name}.json").write_text(json.dumps(pred, ensure_ascii=False))
    else:
        np.save(CACHE / f"pred_{name}.npy", pred)
    print("saved", name, flush=True)


def done(name: str) -> bool:
    return (CACHE / f"pred_{name}.npy").exists() or (CACHE / f"pred_{name}.json").exists()


def tfidf_matrix(books: Books, masked: bool = False):
    texts = [" ".join(book_parts(r, masked).values()) or (r.get("title") or "") for r in books.records]
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=50_000, sublinear_tf=True,
                           min_df=3).fit_transform(texts)


def run_all(task: str, methods, x, books, adj, tag: str) -> None:
    for method in methods:
        name = f"{task}__{method}__{tag}"
        if not done(name):
            save(name, run(task, method, x, books, books.fold, adj))


def main() -> None:
    books = Books()
    for task in ("lcc", "year", "headings"):
        run_all(task, ["baseline"], None, books, None, "none")
    run_all("year", ["author", "author-mid"], None, books, None, "none")
    run_all("lcc", ["tfidf"], tfidf_matrix(books), books, None, "chars")
    run_all("headings", ["tfidf"], tfidf_matrix(books), books, None, "chars")
    run_all("year", ["tfidf"], tfidf_matrix(books), books, None, "chars")
    run_all("year", ["tfidf"], tfidf_matrix(books, masked=True), books, None, "chars-masked")
    embedders = [m for m in [*MODELS, "bge-m3-masked"] if (CACHE / f"emb_{m}.npy").exists()]
    global SNN
    for emb in embedders:
        x = book_vectors(emb, books)
        adj = mean_adj(x)
        SNN = shared_neighbours(x)
        tasks = ("year",) if emb.endswith("-masked") else ("lcc", "year", "headings")
        for task in tasks:
            run_all(task, ["knn", "knn-snn", "linear", "mlp", "sage"], x, books, adj, emb)
        if not emb.endswith("-masked"):
            run_all("headings", ["chou-chu"], x, books, adj, emb)
        xa = np.hstack([x, StandardScaler().fit_transform(author_features(books)) * 0.1])
        run_all("year", ["linear+author"], xa, books, None, emb)
        # Ablations on bge-m3 only: random folds (the same-author leak) and the summary instead of the text
        if emb == "bge-m3":
            for task in ("lcc", "headings"):
                for method in ("knn", "linear"):
                    name = f"{task}__{method}-randomfolds__{emb}"
                    if not done(name):
                        save(name, run(task, method, x, books, books.random_fold))
                name = f"{task}__linear-summary__{emb}"
                if not done(name):
                    save(name, run(task, "linear", book_vectors(emb, books, summary=True), books, books.fold))


if __name__ == "__main__":
    main()

# Book graph (experiment)

A graph of all 3,473 books, in ten languages, where each book links to the books most similar to it. The question is which way of measuring similarity groups books most like the Library of Congress Classification (LCC). LCC is never used to build the graph, only to score it, the way labels are used in graph ML benchmarks. The search app doesn't use any of this. The UI shows it on a separate page, `web/graph.html`.

```sh
python graph/features.py      # book vectors from 2 multilingual models (~20 min first time for 3,473 books), cached in graph/cache/
python graph/experiments.py   # scores every variant, writes graph/results.md (~10 min)
python graph/export.py        # t-SNE layouts + neighbour lists for web/graph.html, in web/graph-data/ (~3 min)
```

## What's compared

- **Book text, leak-free:** each book's passages plus Gutenberg's description, embedded with no title, subjects or class.
- **Embedding models:** both read all ten languages, so books on the same topic in different languages can sit together. `bge-m3` (BAAI/bge-m3, the multilingual search index's model) and `mpnet-ml` (paraphrase-multilingual-mpnet-base-v2, trained to put a sentence and its translations in the same spot). English-only models would mostly sort the books by language.
- **Similarity measures:**
  - cosine
  - whitened cosine: removes the direction all embeddings share
  - CSLS: down-weights "hub" books that are close to everything
  - shared neighbours: two books are close if the same books surround them
  - chunk max-sim: compares passage to passage instead of averaging first
  - TF-IDF word overlap, as a baseline only. Languages share almost no words, so it can't link across them.
- **Graph construction:** kNN at k = 5, 10 and 20, mutual kNN, and a global similarity threshold.
- **Learning from labels:** with 30% of books' classes known, an LDA projection learned from LCC, and GCN, GraphSAGE and GAT classifiers against an MLP that sees no graph.
- **Reference:** the LCC network itself, where books are linked by how many levels of the LCC hierarchy they share.

## Scores

All scores are on held-out books, averaged over 3 stratified splits. That's 3,292 books in 19 main classes with at least 10 books each.

- `p10_class` / `p10_sub`: of a book's 10 most similar books, the share in the same LCC main class / subclass
- `edge_class`: the share of graph links that join books of the same main class
- `nmi`: how well communities found in the graph (Louvain) line up with the main classes
- `vote_f1`: macro-F1 when a book's class is guessed from its labelled neighbours
- `same_lang`: of a book's 10 most similar books, the share in its own language. Not a target: LCC itself is at .32, random at .16, and a value near 1 means the model sorts by language rather than topic

## Findings (full tables in [results.md](results.md))

These are exploratory. LCC is one librarian's view of a book, not ground truth for "similar".

- **Closest to LCC: `bge-m3` with shared neighbours.** p10_class is .609, against .999 for LCC itself and .190 for random links. Random is higher than in the English-only run (.120) because one class, D (history), holds 1,318 of the 3,473 books.
- **The two models match LCC about equally, but mix languages very differently.** `mpnet-ml` puts 39% of a book's 10 closest books in its own language, `bge-m3` 59%. LCC itself is at 32%, so `mpnet-ml` mixes languages about as much as the librarians' classes do, while `bge-m3` leans toward its own language. TF-IDF is at 98%: without a model, each language is an island.
- **Chinese is an island even with the models.** With `bge-m3` and shared neighbours, 98% of a Chinese book's 10 closest books are Chinese (93% with `mpnet-ml`). Nearly all of them are classical texts, far from the modern Chinese the models learned from and far in topic from the European books. Greek mixes in: 52% (26% with `mpnet-ml`).
- **Shared neighbours helps `bge-m3` by about 2 points** over plain cosine (as in the English-only run), but `mpnet-ml` by under 1. Whitening hurts both by about 5 points.
- **How the graph is built matters less than the similarity.** A global threshold gives the cleanest links (69% same class) and the best communities (NMI .410), but leaves 17% of books with no links. kNN keeps every book connected.
- **The graph carries information beyond the vectors.** GraphSAGE reaches macro-F1 .460 against .382 for the same network with no graph. LDA learned from LCC lifts p10_class to .616 but drops the subclass score to .196 and pulls same-language down to 26%, so it learns the main classes and blurs everything finer.
- **Earlier English-only run** (1,000 English books, four English models; [results-english.md](results-english.md)): `mpnet` with shared neighbours was closest (.578), and the search index's `bge-base` with cosine (.509) barely beat TF-IDF (.500).

## The map's layout

The scores above come from the network itself (each book's 10 most similar books, in the model's 1,024 dimensions). The map in `web/graph.html` is a 2D picture of it, and no 2D picture keeps everything, so the layout was chosen by measuring what each method keeps. On `bge-m3` with cosine, 3 runs each (Spearman correlations between the model's own distances and the map's):

| Layout | Neighbours kept | Random pairs | Class links | Class energy distance |
|---|---|---|---|---|
| PCA | 3% | .47 | .53 | .38 |
| t-SNE, random start | 38% | .46 | .82 | .56 |
| **t-SNE, PCA start (used)** | **38%** | .47 | **.84** | .59 |
| UMAP | 26% | .47 | .79 | .60 |
| PaCMAP | 21% | .46 | .80 | .61 |

- **Neighbours kept:** of each book's 10 nearest books in the model, the share also among its 10 nearest on the map.
- **Random pairs:** whether far apart in the model means far apart on the map, on 50,000 random pairs. Every method lands near .46, even PCA, so this is a limit of squeezing the data into 2D, not of one method: distances between far-apart books on the map shouldn't be read literally.
- **Class links:** for each pair of LCC classes, how often one's books are among the other's 10 nearest, against chance; compared between the model and the map. It leans a little toward t-SNE, since it's built from nearest neighbours.
- **Class energy distance:** how far apart two classes' whole spreads of books are. It doesn't average a class into one point, which misleads for spread-out classes like D (history).

t-SNE with a PCA start keeps the most neighbours and class links, is within run-to-run noise of the best on energy distance (PaCMAP's three runs ranged .59 to .64), and gives the same map on every run. UMAP and PaCMAP place classes about as well but keep far fewer of each book's neighbours, which is what the map is for.


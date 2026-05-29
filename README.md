# Extended Boolean Search Engine

A full-text search engine built on the **Extended Boolean Model (EBM)** with TF-IDF weighting. The project features a web interface for interactive querying and an experiment suite for benchmarking inverted index search against sequential (linear) scan.

## Features

- **Inverted index** with normalized TF-IDF weights for fast document retrieval
- **Extended Boolean Model** scoring — supports `AND`, `OR`, `NOT` operators with configurable `p` parameter
- **Two search modes**: inverted index (fast, candidate-based) vs. sequential scan (brute-force full scan)
- **Boolean query parser** — recursive descent parser supporting parentheses and operator precedence
- **Flask web UI** — search form, ranked results list, and document viewer with term highlighting
- **Experiments script** — benchmarks search time vs. dataset size and the effect of the `p` parameter on relevance scores, outputs a chart (`experiments.png`)

## Project Structure

```
vwm_project/
├── app.py              # Flask web application
├── indexer.py          # Index builder, query parser, and EBM scoring
├── exp.py              # Benchmark experiments (speed & p-value analysis)
├── experiments.png     # Output chart from exp.py
├── articles.csv        # Source metadata for the article corpus
├── articles_txt/       # Plain-text documents (text1.txt … text165.txt)
└── templates/
    ├── index.html      # Search page
    └── document.html   # Document viewer with term highlighting
```

## Requirements

- Python 3.10+
- Flask
- NLTK
- NumPy
- Matplotlib

Install dependencies:

```bash
pip install flask nltk numpy matplotlib
```

NLTK stopwords are downloaded automatically on first run.

## Usage

### Web Application

```bash
python app.py
```

The index is built on startup. Open `http://127.0.0.1:5000` in your browser.

**Search syntax:**

| Query | Meaning |
|---|---|
| `neural` | Documents containing *neural* |
| `neural AND learning` | Documents containing both |
| `neural OR model` | Documents containing either |
| `NOT error` | Documents not about errors |
| `(algorithm OR model) AND NOT error` | Combined expression |

Each search returns ranked results with relevance scores and response time. You can switch between **Inverted Index** and **Sequential** modes to compare performance.

### Command-line Mode

`indexer.py` can also run as a standalone CLI:

```bash
python indexer.py
```

### Benchmarks

```bash
python exp.py
```

Runs two experiments over subsets of the corpus (10 → 165 documents) and saves a 4-panel chart to `experiments.png`:

1. **Search Time vs. Dataset Size** — inverted index vs. sequential scan
2. **Speedup** — how many times faster the inverted index is at each size
3. **Effect of `p` on Top-5 Relevance Scores** — for the query `neural AND learning`
4. **Score Spread per `p`** — min / mean / max across top-5 documents

## How It Works

### Indexing (`build_index`)

1. Each `.txt` file is tokenized, lowercased, stripped of stopwords, and stemmed with NLTK's `PorterStemmer`.
2. Term frequency (TF) and document frequency (DF) are computed.
3. TF-IDF weight for each `(term, document)` pair is calculated as `TF × log₂(N / DF)`.
4. Weights are normalized to `[0, 1]` per document by dividing by the document's maximum TF-IDF value.
5. The result is an inverted index: `term → {doc_id: normalized_weight}`.

### Scoring (Extended Boolean Model)

Relevance is computed recursively over the query AST with the EBM formulas (default `p = 2`):

- **AND:** `1 − ( ((1−w₁)ᵖ + (1−w₂)ᵖ) / 2 ) ^ (1/p)`
- **OR:** `( (w₁ᵖ + w₂ᵖ) / 2 ) ^ (1/p)`
- **NOT:** `1 − w`

Only documents with a score above `0.1` are returned.

## License

For educational / research use.

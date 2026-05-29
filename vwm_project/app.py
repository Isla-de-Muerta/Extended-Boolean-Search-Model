import time
import re
import os
from flask import Flask, render_template, request, jsonify, abort
from indexer import build_index, QueryParser, evaluate_score

app = Flask(__name__)

# --- Global index cache (built once at startup) ---
INDEX = None
FILENAMES = None


def get_index():
    global INDEX, FILENAMES
    if INDEX is None:
        print("Building index...")
        INDEX, FILENAMES = build_index("articles_txt")
        print(f"Index ready. Documents: {len(FILENAMES)}")
    return INDEX, FILENAMES


def extract_query_terms(node):
    """Recursively extracts all terms from the query AST tree."""
    if node is None:
        return set()
    op = node[0]
    if op == 'TERM':
        return {node[1]}
    elif op == 'NOT':
        return extract_query_terms(node[1])
    elif op in ('AND', 'OR'):
        return extract_query_terms(node[1]) | extract_query_terms(node[2])
    return set()


def search_inverted_index(ast, index, filenames):
    """
    Indexed search: candidates are taken only from the posting lists
    of the query terms.
    This is the main idea of an inverted index — not to touch the other documents.
    """
    terms = extract_query_terms(ast)

    # Collect candidates from posting lists
    candidate_docs = set()
    for term in terms:
        if term in index:
            candidate_docs.update(index[term].keys())

    results = []
    for doc in candidate_docs:
        score = evaluate_score(ast, doc, index)
        if score > 0.1:
            results.append({"filename": doc, "score": round(score, 4)})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def search_sequential(ast, index, filenames):
    """
    Sequential search: a full scan through all documents in the list.
    Simulates linear scanning without using the index.
    """
    results = []
    for doc in filenames:
        score = evaluate_score(ast, doc, index)
        if score > 0.1:
            results.append({"filename": doc, "score": round(score, 4)})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


@app.route("/")
def index_page():
    return render_template("index.html")


@app.route("/document/<path:filename>")
def view_document(filename):
    index, filenames = get_index()

    if filename not in filenames:
        abort(404)

    filepath = os.path.join("articles_txt", filename)

    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]

    # Get terms from the URL (?q=neural+network)
    query_terms = request.args.get('q', '').strip()
    terms = [t for t in re.findall(r'\w+', query_terms.lower())] if query_terms else []

    return render_template("document.html", filefname=filename, paragraphs=paragraphs, terms=terms)


@app.route("/search", methods=["POST"])
def search():
    data = request.get_json()
    query = data.get("query", "").strip()
    method = data.get("method", "inverted")  # "inverted" | "sequential"

    if not query:
        return jsonify({"error": "Query cannot be empty."}), 400

    index, filenames = get_index()

    try:
        parser = QueryParser(query)
        ast = parser.parse()
    except Exception as e:
        return jsonify({"error": f"Query parsing error: {e}"}), 400

    if ast is None:
        return jsonify({"error": "Failed to parse the query. Please check the syntax."}), 400

    start = time.perf_counter()

    if method == "sequential":
        results = search_sequential(ast, index, filenames)
    else:
        results = search_inverted_index(ast, index, filenames)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 3)

    return jsonify({
        "results": results,
        "count": len(results),
        "time_ms": elapsed_ms,
        "method": method,
        "total_docs": len(filenames),
    })


if __name__ == "__main__":
    # Warm up the index before the first request
    get_index()
    app.run(debug=True)
import os
import math
import re
from pickle import GLOBAL

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from collections import defaultdict

# --- STAGE 1: PREPARATION AND INDEXING (Already working part) ---
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


def preprocess_text(text):
    words = re.findall(r'\b[a-z]+\b', text.lower())
    filtered_words = [w for w in words if w not in stop_words]
    return [stemmer.stem(w) for w in filtered_words]


def build_index(directory_path):
    doc_term_counts = {}
    df = defaultdict(int)

    print("Stage 1: Reading and lemmatizing text (NLTK)...")
    filenames = [f for f in os.listdir(directory_path) if f.endswith(".txt")]
    N = len(filenames)

    for filename in filenames:
        filepath = os.path.join(directory_path, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            terms = preprocess_text(f.read())
            term_counts = defaultdict(int)
            for term in terms: term_counts[term] += 1
            doc_term_counts[filename] = term_counts
            for term in set(terms): df[term] += 1

    inverted_index = defaultdict(dict)

    print("Stage 2: Calculating TF-IDF and normalizing weights to the <0, 1> range...")
    for doc_name, term_counts in doc_term_counts.items():
        doc_tf_idf = {}
        max_tfidf_in_doc = 0.0

        for term, count in term_counts.items():
            tfidf = count * math.log2(N / df[term])
            doc_tf_idf[term] = tfidf
            if tfidf > max_tfidf_in_doc: max_tfidf_in_doc = tfidf

        for term, tfidf in doc_tf_idf.items():
            normalized_weight = tfidf / max_tfidf_in_doc if max_tfidf_in_doc > 0 else 0.0
            inverted_index[term][doc_name] = normalized_weight

    return inverted_index, filenames


# --- STAGE 2: QUERY PARSER (ETF grammar) ---
class QueryParser:
    def __init__(self, query):
        # Tokenize the query: extract words, parentheses, and operators
        self.tokens = re.findall(r'\(|\)|AND|OR|NOT|\w+', query.upper())
        self.pos = 0

    def parse(self):
        return self.parse_or()

    def parse_or(self):
        node = self.parse_and()
        while self.pos < len(self.tokens) and self.tokens[self.pos] == 'OR':
            self.pos += 1
            right = self.parse_and()
            node = ('OR', node, right)
        return node

    def parse_and(self):
        node = self.parse_factor()
        while self.pos < len(self.tokens) and self.tokens[self.pos] == 'AND':
            self.pos += 1
            right = self.parse_factor()
            node = ('AND', node, right)
        return node

    def parse_factor(self):
        if self.pos >= len(self.tokens): return None
        token = self.tokens[self.pos]

        if token == 'NOT':
            self.pos += 1
            return ('NOT', self.parse_factor())
        elif token == '(':
            self.pos += 1
            node = self.parse_or()
            if self.pos < len(self.tokens) and self.tokens[self.pos] == ')':
                self.pos += 1
            return node
        else:
            self.pos += 1
            term = token.lower()
            if term not in stop_words: term = stemmer.stem(term)
            return ('TERM', term)

p = 2

# --- STAGE 3: RELEVANCE SCORING (Extended Boolean Model, p=2) ---
def evaluate_score(node, doc_id, index):
    if node is None: return 0.0

    op = node[0]

    if op == 'TERM':
        term = node[1]
        return index.get(term, {}).get(doc_id, 0.0)

    elif op == 'NOT':
        val = evaluate_score(node[1], doc_id, index)
        return 1.0 - val

    elif op == 'AND':
        val1 = evaluate_score(node[1], doc_id, index)
        val2 = evaluate_score(node[2], doc_id, index)
        # AND formula from lectures (p=2)
        #return 1.0 - math.sqrt(((1.0 - val1) ** 2 + (1.0 - val2) ** 2) / 2.0)
        return 1.0 - (((1.0 - val1) ** p + (1.0 - val2) ** p) / 2.0) ** (1/p)

    elif op == 'OR':
        val1 = evaluate_score(node[1], doc_id, index)
        val2 = evaluate_score(node[2], doc_id, index)
        # OR formula from lectures (p=2)
        #return math.sqrt((val1 ** 2 + val2 ** 2) / 2.0)
        return (((val1) ** p + (val2) ** p) / 2.0) ** (1/p)

    return 0.0


# --- SEARCH ENGINE RUN ---
if __name__ == "__main__":
    folder = "articles_txt"  # Folder with documents

    index, all_docs = build_index(folder)

    if index:
        print(f"\n✅ Index is ready! Documents processed: {len(all_docs)}")
        print("💡 Supported operators: AND, OR, NOT and parentheses ().")
        print("💡 Example: (algorithm OR model) AND NOT error\n")

        while True:
            query = input("Enter query (or 'exit' to quit): ")
            if query.lower() == 'exit':
                break

            parser = QueryParser(query)
            ast = parser.parse()

            results = []
            for doc in all_docs:
                score = evaluate_score(ast, doc, index)
                # Keep only documents with some relevance (>0.1)
                if score > 0.1:
                    results.append((doc, round(score, 4)))

            results.sort(key=lambda x: x[1], reverse=True)

            if not results:
                print("   No results found.\n")
            else:
                print(f"   Matches found: {len(results)}")
                for rank, (doc, score) in enumerate(results[:15], start=1):
                    print(f"   {rank}. {doc} (Relevance: {score})")
                print("-" * 40 + "\n")
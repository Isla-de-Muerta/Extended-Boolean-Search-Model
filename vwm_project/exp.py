import time
import math
import re
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

ARTICLES_DIR = "articles_txt"

# ── Preprocessing ──────────────────────────────────────────────────────────────

def preprocess(text):
    words = re.findall(r'\b[a-z]+\b', text.lower())
    return [stemmer.stem(w) for w in words if w not in stop_words]


# ── Index ──────────────────────────────────────────────────────────────────────

def build_index(filenames):
    doc_term_counts = {}
    df = defaultdict(int)
    N = len(filenames)
    for fname in filenames:
        terms = preprocess(open(os.path.join(ARTICLES_DIR, fname), encoding='utf-8').read())
        tc = defaultdict(int)
        for t in terms: tc[t] += 1
        doc_term_counts[fname] = tc
        for t in set(terms): df[t] += 1
    inv = defaultdict(dict)
    for doc, tc in doc_term_counts.items():
        tfidf = {t: c * math.log2(N / df[t]) for t, c in tc.items() if df[t]}
        mx = max(tfidf.values(), default=1)
        for t, w in tfidf.items():
            inv[t][doc] = w / mx if mx else 0
    return inv, filenames


# ── Score & Parser ─────────────────────────────────────────────────────────────

def score(node, doc, idx, p=2):
    if node is None: return 0.0
    op = node[0]
    if op == 'TERM': return idx.get(node[1], {}).get(doc, 0.0)
    if op == 'NOT':  return 1.0 - score(node[1], doc, idx, p)
    v1 = score(node[1], doc, idx, p)
    v2 = score(node[2], doc, idx, p)
    if op == 'AND': return 1.0 - (((1-v1)**p + (1-v2)**p) / 2) ** (1/p)
    if op == 'OR':  return ((v1**p + v2**p) / 2) ** (1/p)
    return 0.0


def parse(q):
    tokens = re.findall(r'\(|\)|AND|OR|NOT|\w+', q.upper())
    pos = [0]
    def parse_or():
        node = parse_and()
        while pos[0] < len(tokens) and tokens[pos[0]] == 'OR':
            pos[0] += 1; node = ('OR', node, parse_and())
        return node
    def parse_and():
        node = parse_factor()
        while pos[0] < len(tokens) and tokens[pos[0]] == 'AND':
            pos[0] += 1; node = ('AND', node, parse_factor())
        return node
    def parse_factor():
        if pos[0] >= len(tokens): return None
        t = tokens[pos[0]]
        if t == 'NOT':
            pos[0] += 1; return ('NOT', parse_factor())
        if t == '(':
            pos[0] += 1
            node = parse_or()
            if pos[0] < len(tokens) and tokens[pos[0]] == ')': pos[0] += 1
            return node
        pos[0] += 1
        term = t.lower()
        return ('TERM', stemmer.stem(term) if term not in stop_words else term)
    return parse_or()


def get_terms(node):
    if node is None: return set()
    if node[0] == 'TERM': return {node[1]}
    if node[0] == 'NOT': return get_terms(node[1])
    return get_terms(node[1]) | get_terms(node[2])


# ── Experiments ────────────────────────────────────────────────────────────────

QUERIES = [
    "neural AND network",
    "learning OR model",
    "algorithm AND NOT error",
    "(neural OR deep) AND learning",
]
SIZES = [25, 50, 75, 100, 150, 200, 250, 300, 337]
P_VALUES = [1, 2, 3, 5, 10]
RUNS = 10  # Повторений для усреднения


def experiment_speed(all_files):
    print("Experiment 1: Speed comparison (Inverted vs Sequential)")
    inv_times, seq_times = [], []
    for size in SIZES:
        subset = all_files[:size]
        idx, fnames = build_index(subset)
        i_acc, s_acc = [], []
        for q in QUERIES:
            ast = parse(q)
            terms = get_terms(ast)

            t0 = time.perf_counter()
            for _ in range(RUNS):
                cands = {doc for t in terms if t in idx for doc in idx[t]}
                [(doc, score(ast, doc, idx)) for doc in cands]
            i_acc.append((time.perf_counter() - t0) / RUNS * 1000)

            t0 = time.perf_counter()
            for _ in range(RUNS):
                [(doc, score(ast, doc, idx)) for doc in fnames]
            s_acc.append((time.perf_counter() - t0) / RUNS * 1000)

        inv_times.append(sum(i_acc) / len(i_acc))
        seq_times.append(sum(s_acc) / len(s_acc))
        print(f"  {size:>4} docs | Inverted: {inv_times[-1]:.3f} ms | "
              f"Sequential: {seq_times[-1]:.3f} ms | Speedup: {seq_times[-1]/inv_times[-1]:.1f}×")
    return inv_times, seq_times


def experiment_p(all_files):
    print("\nExperiment 2: Effect of p on relevance scores (query: 'neural AND learning')")
    idx, fnames = build_index(all_files)
    ast = parse("neural AND learning")
    results = {}
    for p in P_VALUES:
        ranked = sorted([(doc, score(ast, doc, idx, p)) for doc in fnames],
                        key=lambda x: x[1], reverse=True)
        top5 = [s for _, s in ranked[:5]]
        results[p] = top5
        print(f"  p={p:>2}: top-5 scores = {[round(s, 4) for s in top5]}")
    return results


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot(inv_times, seq_times, results_by_p):
    dark_bg   = '#0f1117'
    card_bg   = '#1e2130'
    border    = '#2d3347'
    indigo    = '#6366f1'
    violet    = '#818cf8'
    amber     = '#f59e0b'
    green     = '#34d399'
    text_main = '#e2e8f0'
    text_dim  = '#94a3b8'

    fig = plt.figure(figsize=(16, 11), facecolor=dark_bg)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35,
                           left=0.07, right=0.96, top=0.88, bottom=0.09)

    def style(ax, title):
        ax.set_facecolor(card_bg)
        for sp in ax.spines.values(): sp.set_edgecolor(border)
        ax.tick_params(colors=text_dim, labelsize=9)
        ax.xaxis.label.set_color(text_dim)
        ax.yaxis.label.set_color(text_dim)
        ax.set_title(title, color=text_main, fontsize=11, fontweight='bold', pad=10)
        ax.grid(color=border, linewidth=0.6, linestyle='--', alpha=0.7)

    # 1 — Search time vs size
    ax1 = fig.add_subplot(gs[0, 0])
    style(ax1, 'Search Time vs Dataset Size')
    ax1.plot(SIZES, seq_times, color=amber, lw=2.2, marker='o', ms=5, label='Sequential Search')
    ax1.plot(SIZES, inv_times, color=indigo, lw=2.2, marker='s', ms=5, label='Inverted Index')
    ax1.fill_between(SIZES, inv_times, seq_times, alpha=0.08, color=violet)
    ax1.set_xlabel('Number of Documents')
    ax1.set_ylabel('Average Time (ms)')
    ax1.legend(facecolor=card_bg, edgecolor=border, labelcolor=text_main, fontsize=9)

    # 2 — Speedup bars
    ax2 = fig.add_subplot(gs[0, 1])
    style(ax2, 'Speedup: Sequential / Inverted Index')
    speedups = [s / i if i > 0 else 0 for s, i in zip(seq_times, inv_times)]
    bars = ax2.bar(SIZES, speedups, color=indigo, width=12, zorder=3)
    for bar, val in zip(bars, speedups):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                 f'{val:.1f}×', ha='center', va='bottom', color=text_main, fontsize=8)
    ax2.set_xlabel('Number of Documents')
    ax2.set_ylabel('Speedup (×)')

    # 3 — p-value grouped bars
    ax3 = fig.add_subplot(gs[1, 0])
    style(ax3, 'Effect of p on Top-5 Relevance Scores\n(query: "neural AND learning")')
    palette = [indigo, violet, green, amber, '#f87171']
    x = np.arange(len(P_VALUES))
    w = 0.15
    for i in range(5):
        vals = [results_by_p[p][i] if i < len(results_by_p[p]) else 0 for p in P_VALUES]
        ax3.bar(x + i * w, vals, w, label=f'Rank {i+1}', color=palette[i], zorder=3)
    ax3.set_xlabel('p value')
    ax3.set_ylabel('Relevance Score')
    ax3.set_xticks(x + w * 2)
    ax3.set_xticklabels([f'p={p}' for p in P_VALUES])
    ax3.legend(facecolor=card_bg, edgecolor=border, labelcolor=text_main, fontsize=8)

    # 4 — Score spread per p
    ax4 = fig.add_subplot(gs[1, 1])
    style(ax4, 'Score Spread Across Top-5 Documents per p')
    means = [sum(results_by_p[p]) / 5 for p in P_VALUES]
    maxes = [max(results_by_p[p]) for p in P_VALUES]
    mins  = [min(results_by_p[p]) for p in P_VALUES]
    ax4.plot(P_VALUES, means, color=green, lw=2, marker='D', ms=6, label='Mean', zorder=3)
    ax4.plot(P_VALUES, maxes, color=violet, lw=1.5, ls='--', marker='^', ms=5, label='Max')
    ax4.plot(P_VALUES, mins,  color=amber,  lw=1.5, ls='--', marker='v', ms=5, label='Min')
    ax4.fill_between(P_VALUES, mins, maxes, alpha=0.1, color=green)
    ax4.set_xlabel('p value')
    ax4.set_ylabel('Relevance Score')
    ax4.set_xticks(P_VALUES)
    ax4.legend(facecolor=card_bg, edgecolor=border, labelcolor=text_main, fontsize=9)

    fig.suptitle('Extended Boolean Search — Experiments',
                 color=text_main, fontsize=16, fontweight='bold', y=0.95)
    plt.savefig('experiments.png', dpi=150, bbox_inches='tight', facecolor=dark_bg)
    print("\nSaved: experiments.png")


# ── Table ──────────────────────────────────────────────────────────────────────

def print_table(inv_times, seq_times):
    print("\n" + "═" * 58)
    print(f"{'Docs':>6} │ {'Inverted (ms)':>14} │ {'Sequential (ms)':>16} │ {'Speedup':>8}")
    print("─" * 58)
    for s, i, q in zip(SIZES, inv_times, seq_times):
        print(f"{s:>6} │ {i:>14.3f} │ {q:>16.3f} │ {q/i:>7.1f}×")
    print("═" * 58)


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    all_files = sorted(
        [f for f in os.listdir(ARTICLES_DIR) if f.endswith('.txt')],
        key=lambda x: int(re.search(r'\d+', x).group())
    )
    print(f"Total documents: {len(all_files)}\n")

    inv_times, seq_times = experiment_speed(all_files)
    results_by_p = experiment_p(all_files)

    print_table(inv_times, seq_times)
    plot(inv_times, seq_times, results_by_p)
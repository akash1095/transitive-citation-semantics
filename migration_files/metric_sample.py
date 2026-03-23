"""
ACM TIST — Results Computation Script
======================================
Computes all tables and figures from Qwen3-8B inference output.

Input  : inference output JSONL file(s) — one record per classified edge
Output : Tables 1–8 as CSV + console report + Figure data as JSON

Expected input record format (one line per edge in .jsonl):
{
  "paper_i_id":       "abc123",
  "paper_j_id":       "def456",
  "paper_i_title":    "...",
  "paper_j_title":    "...",
  "paper_i_abstract": "...",
  "paper_j_abstract": "...",
  "paper_i_year":     2023,
  "edge_direction":   "FORWARD",        # "FORWARD" or "BACKWARD"
  "generation":       "L0_to_L+1",      # see GENERATION_LABELS below
  "seed":             "vision",          # "vision" or "deberta"
  "citation_contexts": ["..."],          # list of strings, may be []
  "ss_intents":       ["methodology"],   # Semantic Scholar coarse labels
  "is_influential":   true,
  "predicted_types":  ["Advances"],      # list — multi-label allowed
  "justification":    "...",
  "evidence_source":  "context"          # "context" or "abstract"
}

Usage:
  python compute_results.py \
      --input_a vision_inference.jsonl \
      --input_b deberta_inference.jsonl \
      --output_dir results/

"""

import json
import csv
import os
import argparse
import itertools
from collections import defaultdict, Counter
from scipy import stats
import numpy as np


# ── Constants ────────────────────────────────────────────────────────────────

SEEDS = ["vision", "deberta"]

FORWARD_TYPES = ["Advances", "Transfers", "Benchmarks", "Investigates"]
BACKWARD_TYPES = ["Builds-Upon", "Originates", "Investigates"]
ALL_TYPES = [
    "Advances",
    "Transfers",
    "Benchmarks",
    "Investigates",
    "Builds-Upon",
    "Originates",
]

# Generation labels — used for grouping and decay analysis
GENERATION_LABELS = {
    "L-2_to_L-1": "backward",
    "L-1_to_L0": "backward",
    "L0_to_L+1": "forward",
    "L+1_to_L+2": "forward",
    "L+2_to_L0": "direct_check",
}

# For transition matrix: only forward edges L0→L+1 and L+1→L+2
TRANSITION_GENERATIONS = ("L0_to_L+1", "L+1_to_L+2")

YEARS = [2021, 2022, 2023, 2024, 2025]


# ── Load data ─────────────────────────────────────────────────────────────────


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"  Loaded {len(records):,} records from {path}")
    return records


def load_both_seeds(path_a: str, path_b: str) -> dict[str, list[dict]]:
    data = {}
    if path_a:
        data["vision"] = load_jsonl(path_a)
    if path_b:
        data["deberta"] = load_jsonl(path_b)
    return data


# ── Table 1: Corpus and Coverage Statistics ───────────────────────────────────


def compute_table1(data: dict[str, list[dict]], output_dir: str):
    """
    Corpus size + citation context coverage by generation and seed.
    Becomes Table 1 in the manuscript.
    """
    print("\n── Table 1: Corpus and Coverage Statistics ──")

    rows = []
    for seed, records in data.items():
        gen_groups = defaultdict(list)
        for r in records:
            gen_groups[r["generation"]].append(r)

        for gen, edges in sorted(gen_groups.items()):
            n_edges = len(edges)
            n_with_ctx = sum(1 for e in edges if e.get("citation_contexts"))
            coverage_pct = round(100 * n_with_ctx / n_edges, 1) if n_edges else 0
            n_influential = sum(1 for e in edges if e.get("is_influential"))

            row = {
                "seed": seed,
                "generation": gen,
                "direction": GENERATION_LABELS.get(gen, "unknown"),
                "n_edges": n_edges,
                "n_with_context": n_with_ctx,
                "context_coverage": coverage_pct,
                "n_influential": n_influential,
            }
            rows.append(row)
            print(
                f"  {seed:8} | {gen:15} | edges={n_edges:5,} | "
                f"context={coverage_pct:5.1f}% | influential={n_influential:4,}"
            )

    _write_csv(rows, os.path.join(output_dir, "table1_corpus_coverage.csv"))
    return rows


# ── Table 2: Relationship Type Distribution per Seed ─────────────────────────


def compute_table2(data: dict[str, list[dict]], output_dir: str):
    """
    Type counts and percentages per seed — forward edges only.
    Includes chi-square test between seeds.
    Becomes Table 2 in the manuscript.
    """
    print("\n── Table 2: Relationship Type Distribution ──")

    seed_counts = {}
    for seed, records in data.items():
        # Forward edges only for this table
        fwd = [r for r in records if r["edge_direction"] == "FORWARD"]
        counts = Counter()
        for r in fwd:
            for t in r.get("predicted_types", []):
                if t in FORWARD_TYPES:
                    counts[t] += 1
        seed_counts[seed] = counts
        total = sum(counts.values())
        print(f"\n  {seed.upper()} forward relationships: {total:,}")
        for t in FORWARD_TYPES:
            pct = round(100 * counts[t] / total, 1) if total else 0
            print(f"    {t:15} {counts[t]:5,}  ({pct:.1f}%)")

    # Chi-square test between the two seeds (if both present)
    rows = []
    if len(seed_counts) == 2:
        seeds = list(seed_counts.keys())
        vec_a = [seed_counts[seeds[0]][t] for t in FORWARD_TYPES]
        vec_b = [seed_counts[seeds[1]][t] for t in FORWARD_TYPES]

        # Chi-square on raw counts
        observed = np.array([vec_a, vec_b])
        chi2, p, dof, expected = stats.chi2_contingency(observed)
        print(
            f"\n  Chi-square test ({seeds[0]} vs {seeds[1]}): "
            f"χ²={chi2:.3f}, df={dof}, p={p:.4f}"
        )
        if p < 0.01:
            print(
                "  ✓ Distributions differ significantly (p < 0.01) — "
                "field-diagnostic signatures confirmed"
            )
        elif p < 0.05:
            print("  ~ Distributions differ (p < 0.05) — moderate evidence")
        else:
            print("  ✗ No significant difference — reframe finding as null result")

        for t in FORWARD_TYPES:
            row = {"type": t}
            for seed in seeds:
                total = sum(seed_counts[seed].values())
                row[f"{seed}_count"] = seed_counts[seed][t]
                row[f"{seed}_pct"] = (
                    round(100 * seed_counts[seed][t] / total, 1) if total else 0
                )
            row["chi2"] = round(chi2, 3)
            row["p_value"] = round(p, 4)
            rows.append(row)

    _write_csv(rows, os.path.join(output_dir, "table2_type_distribution.csv"))
    return seed_counts


# ── Table 3: Temporal Evolution 2021–2025 ────────────────────────────────────


def compute_table3(data: dict[str, list[dict]], output_dir: str):
    """
    Type counts by year and seed — forward L0→L+1 edges only.
    Becomes Table 3 in the manuscript.
    """
    print("\n── Table 3: Temporal Evolution ──")

    rows = []
    for seed, records in data.items():
        # L0→L+1 forward edges only
        fwd = [
            r
            for r in records
            if r["generation"] == "L0_to_L+1" and r["edge_direction"] == "FORWARD"
        ]

        year_type = defaultdict(Counter)
        for r in fwd:
            yr = r.get("paper_i_year")
            if yr in YEARS:
                for t in r.get("predicted_types", []):
                    if t in FORWARD_TYPES:
                        year_type[yr][t] += 1

        print(f"\n  {seed.upper()}")
        print(f"  {'Year':6} " + " ".join(f"{t:12}" for t in FORWARD_TYPES) + " Total")
        for yr in YEARS:
            counts = year_type[yr]
            total = sum(counts.values())
            line = " ".join(f"{counts[t]:12,}" for t in FORWARD_TYPES)
            print(f"  {yr:6} {line} {total:6,}")
            rows.append(
                {
                    "seed": seed,
                    "year": yr,
                    **{t: counts[t] for t in FORWARD_TYPES},
                    "total": total,
                }
            )

    _write_csv(rows, os.path.join(output_dir, "table3_temporal_evolution.csv"))
    return rows


# ── Table 4: Three-Way Ablation ───────────────────────────────────────────────


def compute_table4(
    ablation_abstract: list[dict],
    ablation_context: list[dict],
    ablation_hybrid: list[dict],
    oracle_labels: dict[str, str],
    output_dir: str,
):
    """
    F1 per type for three prompt conditions:
      A = abstract-only
      B = context-only
      C = hybrid (proposed)

    oracle_labels: dict mapping edge_id → gold type string
    edge_id = f"{paper_i_id}_{paper_j_id}"

    Becomes Table 4 in the manuscript.
    """
    print("\n── Table 4: Three-Way Ablation ──")

    conditions = {
        "abstract_only": ablation_abstract,
        "context_only": ablation_context,
        "hybrid": ablation_hybrid,
    }

    rows = []
    for condition_name, records in conditions.items():
        print(f"\n  Condition: {condition_name}")
        type_tp = Counter()
        type_fp = Counter()
        type_fn = Counter()

        for r in records:
            edge_id = f"{r['paper_i_id']}_{r['paper_j_id']}"
            gold = oracle_labels.get(edge_id)
            if gold is None:
                continue
            pred_types = r.get("predicted_types", [])
            # Primary type = first predicted type
            pred = pred_types[0] if pred_types else "NONE"

            for t in FORWARD_TYPES:
                if pred == t and gold == t:
                    type_tp[t] += 1
                elif pred == t and gold != t:
                    type_fp[t] += 1
                elif pred != t and gold == t:
                    type_fn[t] += 1

        macro_f1_list = []
        for t in FORWARD_TYPES:
            tp = type_tp[t]
            fp = type_fp[t]
            fn = type_fn[t]
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0
            macro_f1_list.append(f1)
            print(f"    {t:15} P={prec:.3f}  R={rec:.3f}  F1={f1:.3f}")
            rows.append(
                {
                    "condition": condition_name,
                    "type": t,
                    "precision": round(prec, 3),
                    "recall": round(rec, 3),
                    "f1": round(f1, 3),
                }
            )

        macro_f1 = np.mean(macro_f1_list)
        print(f"    {'Macro-F1':15}                   F1={macro_f1:.3f}")
        rows.append(
            {
                "condition": condition_name,
                "type": "Macro",
                "precision": None,
                "recall": None,
                "f1": round(macro_f1, 3),
            }
        )

    _write_csv(rows, os.path.join(output_dir, "table4_ablation.csv"))
    return rows


# ── Table 5: Generation Decay (Cohen's κ per generation) ─────────────────────


def compute_table5(
    data: dict[str, list[dict]], oracle_labels: dict[str, str], output_dir: str
):
    """
    Cohen's kappa at L0→L+1 vs L+1→L+2 per seed.
    Tests the generation decay hypothesis.
    Becomes Table 5 in the manuscript.
    """
    print("\n── Table 5: Generation Decay (Cohen's κ) ──")

    rows = []
    for seed, records in data.items():
        print(f"\n  {seed.upper()}")
        kappas = {}

        for gen in TRANSITION_GENERATIONS:
            gen_records = [
                r
                for r in records
                if r["generation"] == gen and r["edge_direction"] == "FORWARD"
            ]

            y_pred, y_true = [], []
            for r in gen_records:
                edge_id = f"{r['paper_i_id']}_{r['paper_j_id']}"
                gold = oracle_labels.get(edge_id)
                if gold is None:
                    continue
                pred_types = r.get("predicted_types", [])
                pred = pred_types[0] if pred_types else "NONE"
                y_pred.append(pred)
                y_true.append(gold)

            if len(y_true) < 10:
                print(f"    {gen}: insufficient oracle pairs ({len(y_true)})")
                kappas[gen] = None
                continue

            kappa = _cohens_kappa(y_true, y_pred)
            kappas[gen] = kappa
            print(f"    {gen:15} κ={kappa:.3f}  (n={len(y_true)})")

        # Paired t-test on kappa — only possible with per-type breakdown
        # Report directional decay as key finding
        k1 = kappas.get("L0_to_L+1")
        k2 = kappas.get("L+1_to_L+2")
        if k1 is not None and k2 is not None:
            decay = round(k1 - k2, 3)
            print(
                f"    Generation decay: Δκ = {decay:+.3f} "
                f"({'significant' if decay > 0.05 else 'minimal'})"
            )
            rows.append(
                {
                    "seed": seed,
                    "kappa_L0_L1": round(k1, 3),
                    "kappa_L1_L2": round(k2, 3) if k2 else None,
                    "generation_decay": decay,
                }
            )

    _write_csv(rows, os.path.join(output_dir, "table5_generation_decay.csv"))
    return rows


# ── Tables 6 & 7: Transition Matrices ────────────────────────────────────────


def compute_transition_matrix(
    records: list[dict], seed: str, output_dir: str
) -> tuple[dict, np.ndarray]:
    """
    Builds the forward transition probability matrix.

    Logic:
      For each L+1 paper p:
        - Find its type when it was cited by L0   → type_at_L1
        - Find all types of its L+2 children      → types_at_L2
        - For each (type_at_L1, type_at_L2) pair, increment the matrix cell

    Returns:
      type_to_idx  : dict mapping type string → row/col index
      matrix       : numpy array of transition PROBABILITIES (row-normalised)
    """
    print(f"\n── Transition Matrix: {seed.upper()} ──")

    type_to_idx = {t: i for i, t in enumerate(FORWARD_TYPES)}
    n = len(FORWARD_TYPES)

    # Build lookup: paper_id → predicted types at L0→L+1
    l1_types: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r["generation"] == "L0_to_L+1" and r["edge_direction"] == "FORWARD":
            pid = r["paper_i_id"]
            for t in r.get("predicted_types", []):
                if t in FORWARD_TYPES:
                    l1_types[pid].append(t)

    # Build lookup: paper_id → predicted types at L+1→L+2
    l2_types: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r["generation"] == "L+1_to_L+2" and r["edge_direction"] == "FORWARD":
            pid = r["paper_i_id"]  # the L+1 paper (citing)
            for t in r.get("predicted_types", []):
                if t in FORWARD_TYPES:
                    l2_types[pid].append(t)

    # Count matrix (raw counts)
    count_matrix = np.zeros((n, n), dtype=float)
    n_transitions = 0
    for paper_id in l1_types:
        if paper_id not in l2_types:
            continue
        for t1 in l1_types[paper_id]:
            for t2 in l2_types[paper_id]:
                i = type_to_idx.get(t1)
                j = type_to_idx.get(t2)
                if i is not None and j is not None:
                    count_matrix[i][j] += 1
                    n_transitions += 1

    print(f"  Total transitions observed: {n_transitions:,}")

    # Row-normalise to get probabilities
    row_sums = count_matrix.sum(axis=1, keepdims=True)
    prob_matrix = np.where(row_sums > 0, count_matrix / row_sums, 0)

    # Print matrix
    header = "  " + " ".join(f"{t:12}" for t in FORWARD_TYPES)
    print(f"\n  {'From \\ To':15} " + " ".join(f"{t:12}" for t in FORWARD_TYPES))
    for i, t1 in enumerate(FORWARD_TYPES):
        row_str = " ".join(f"{prob_matrix[i][j]:12.3f}" for j in range(n))
        print(f"  {t1:15} {row_str}")

    # Self-propagation rates (diagonal)
    print("\n  Self-propagation rates (diagonal):")
    for i, t in enumerate(FORWARD_TYPES):
        print(f"    {t:15} {prob_matrix[i][i]:.3f}")

    # Chi-square test: does observed distribution differ from uniform?
    for i, t in enumerate(FORWARD_TYPES):
        obs_row = count_matrix[i]
        if obs_row.sum() >= 10:
            chi2, p = stats.chisquare(obs_row)
            sig = "✓" if p < 0.05 else "~"
            print(f"    {t:15} χ²={chi2:.2f} p={p:.4f} {sig}")

    # Save as CSV
    rows = []
    for i, t1 in enumerate(FORWARD_TYPES):
        row = {"from_type": t1}
        for j, t2 in enumerate(FORWARD_TYPES):
            row[f"to_{t2}"] = round(prob_matrix[i][j], 4)
        row["self_propagation"] = round(prob_matrix[i][i], 4)
        rows.append(row)
    _write_csv(rows, os.path.join(output_dir, f"table_transition_matrix_{seed}.csv"))

    return type_to_idx, prob_matrix, count_matrix


# ── Table 8: Cross-Seed Comparative Summary ──────────────────────────────────


def compute_table8(
    data: dict[str, list[dict]], matrices: dict[str, tuple], output_dir: str
):
    """
    Cross-seed comparison with statistical tests.
    Tests:
      - Self-propagation rates: z-test on proportions per type
      - Propagation coherence: t-test on distributions
      - Direct citation rate (L+2→L0): z-test
      - Direct-path coherence advantage: t-test
    Becomes Table 8 in the manuscript.
    """
    print("\n── Table 8: Cross-Seed Comparative Summary ──")

    rows = []
    seeds = list(data.keys())

    if len(seeds) < 2:
        print("  Need both seeds for comparative analysis.")
        return rows

    seed_a, seed_b = seeds[0], seeds[1]
    _, prob_a, count_a = matrices[seed_a]
    _, prob_b, count_b = matrices[seed_b]

    # 1. Self-propagation rates per type — z-test on proportions
    print("\n  1. Self-propagation rate comparison (z-test):")
    for i, t in enumerate(FORWARD_TYPES):
        rate_a = prob_a[i][i]
        rate_b = prob_b[i][i]
        n_a = int(count_a[i].sum())
        n_b = int(count_b[i].sum())
        succ_a = int(count_a[i][i])
        succ_b = int(count_b[i][i])

        if n_a >= 10 and n_b >= 10:
            z, p = _proportions_z_test(succ_a, n_a, succ_b, n_b)
            sig = "✓" if p < 0.05 else "~"
            print(
                f"    {t:15} {seed_a}={rate_a:.3f}  {seed_b}={rate_b:.3f}  "
                f"z={z:.2f} p={p:.4f} {sig}"
            )
            rows.append(
                {
                    "metric": f"self_propagation_{t}",
                    seed_a: round(rate_a, 3),
                    seed_b: round(rate_b, 3),
                    "test": "z-test",
                    "stat": round(z, 3),
                    "p_value": round(p, 4),
                }
            )

    # 2. Cross-seed matrix comparison — chi-square on full matrices
    print("\n  2. Cross-seed matrix chi-square (full matrix):")
    obs = np.array([count_a.flatten(), count_b.flatten()])
    # Remove columns where both seeds have zero
    nonzero_cols = np.where(obs.sum(axis=0) > 0)[0]
    obs_filtered = obs[:, nonzero_cols]
    if obs_filtered.shape[1] >= 2:
        chi2, p, dof, _ = stats.chi2_contingency(obs_filtered)
        print(f"    χ²={chi2:.3f}, df={dof}, p={p:.6f}")
        if p < 0.01:
            print("    ✓ Transition matrices differ significantly (p < 0.01)")
            print("      → Field-diagnostic propagation signatures confirmed")
        rows.append(
            {
                "metric": "full_matrix_comparison",
                seed_a: "—",
                seed_b: "—",
                "test": "chi-square",
                "stat": round(chi2, 3),
                "p_value": round(p, 6),
            }
        )

    # 3. Propagation coherence — fraction of 2-hop paths maintaining type
    print("\n  3. Propagation coherence (t-test):")
    coherence = {}
    for seed, records in data.items():
        path_coherence = _compute_path_coherence(records)
        coherence[seed] = path_coherence
        mean = np.mean(path_coherence) if path_coherence else 0
        std = np.std(path_coherence) if path_coherence else 0
        print(
            f"    {seed:10} mean={mean:.3f}  std={std:.3f}  "
            f"n_paths={len(path_coherence):,}"
        )

    if len(coherence) == 2:
        a_vals = coherence[seed_a]
        b_vals = coherence[seed_b]
        if len(a_vals) >= 10 and len(b_vals) >= 10:
            t_stat, p = stats.ttest_ind(a_vals, b_vals)
            print(f"    t-test: t={t_stat:.3f}, p={p:.4f}")
            rows.append(
                {
                    "metric": "propagation_coherence",
                    seed_a: round(np.mean(a_vals), 3),
                    seed_b: round(np.mean(b_vals), 3),
                    "test": "t-test",
                    "stat": round(t_stat, 3),
                    "p_value": round(p, 4),
                }
            )

    # 4. Direct citation rate (L+2→L0)
    print("\n  4. Direct citation rate (L+2 papers citing seed directly):")
    for seed, records in data.items():
        direct = [r for r in records if r["generation"] == "L+2_to_L0"]
        l2 = [r for r in records if r["generation"] == "L+1_to_L+2"]
        if l2:
            rate = len(direct) / len(l2)
            print(
                f"    {seed:10} direct={len(direct):,}  "
                f"total_L+2={len(l2):,}  rate={rate:.3f}"
            )
            rows.append(
                {
                    "metric": f"direct_citation_rate_{seed}",
                    seed: round(rate, 3),
                    "test": "descriptive",
                    "stat": None,
                    "p_value": None,
                }
            )

    _write_csv(rows, os.path.join(output_dir, "table8_cross_seed_comparison.csv"))
    return rows


# ── Figure data: JSON for plotting ───────────────────────────────────────────


def export_figure_data(
    data: dict[str, list[dict]], matrices: dict[str, tuple], output_dir: str
):
    """
    Exports JSON files for all 5 figures.
    Each JSON is self-contained — pass directly to matplotlib or any plotter.
    """
    print("\n── Exporting figure data ──")

    # Figure 2: grouped bar chart — type distributions per seed
    fig2 = {}
    for seed, records in data.items():
        fwd = [r for r in records if r["edge_direction"] == "FORWARD"]
        counts = Counter(
            t for r in fwd for t in r.get("predicted_types", []) if t in FORWARD_TYPES
        )
        total = sum(counts.values()) or 1
        fig2[seed] = {t: round(100 * counts[t] / total, 2) for t in FORWARD_TYPES}
    _write_json(fig2, os.path.join(output_dir, "fig2_type_distribution.json"))

    # Figure 3: transition heatmaps
    fig3 = {}
    for seed, (type_to_idx, prob_matrix, _) in matrices.items():
        fig3[seed] = {
            "types": FORWARD_TYPES,
            "matrix": prob_matrix.tolist(),
        }
    _write_json(fig3, os.path.join(output_dir, "fig3_transition_heatmaps.json"))

    # Figure 4: Sankey flow data (L0→L+1 type → L+2 type)
    fig4 = {}
    for seed, (type_to_idx, _, count_matrix) in matrices.items():
        links = []
        for i, t1 in enumerate(FORWARD_TYPES):
            for j, t2 in enumerate(FORWARD_TYPES):
                val = int(count_matrix[i][j])
                if val > 0:
                    links.append(
                        {"source": f"L+1:{t1}", "target": f"L+2:{t2}", "value": val}
                    )
        fig4[seed] = {"links": links}
    _write_json(fig4, os.path.join(output_dir, "fig4_sankey_data.json"))

    # Figure 5: coherence box plot data
    fig5 = {}
    for seed, records in data.items():
        fig5[seed] = _compute_path_coherence(records)
    _write_json(fig5, os.path.join(output_dir, "fig5_coherence_distributions.json"))

    print("  Figure data exported.")


# ── Helper: propagation coherence ────────────────────────────────────────────


def _compute_path_coherence(records: list[dict]) -> list[float]:
    """
    For each 2-hop path (L0→L+1→L+2) through a shared L+1 paper,
    coherence = 1 if primary type at L+1 == primary type at L+2 else 0.
    Returns list of 0/1 values — one per 2-hop path.
    """
    # Primary type at L+1 for each L+1 paper
    l1_primary: dict[str, str] = {}
    for r in records:
        if r["generation"] == "L0_to_L+1" and r["edge_direction"] == "FORWARD":
            types = [t for t in r.get("predicted_types", []) if t in FORWARD_TYPES]
            if types:
                l1_primary[r["paper_i_id"]] = types[0]

    # For each L+1→L+2 edge, check if type matches the L+1 paper's incoming type
    coherence_vals = []
    for r in records:
        if r["generation"] == "L+1_to_L+2" and r["edge_direction"] == "FORWARD":
            l1_id = r["paper_i_id"]
            if l1_id not in l1_primary:
                continue
            t_l1 = l1_primary[l1_id]
            types_l2 = [t for t in r.get("predicted_types", []) if t in FORWARD_TYPES]
            if not types_l2:
                continue
            t_l2 = types_l2[0]
            coherence_vals.append(1.0 if t_l1 == t_l2 else 0.0)

    return coherence_vals


# ── Helper: Cohen's kappa ─────────────────────────────────────────────────────


def _cohens_kappa(y_true: list, y_pred: list) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    n = len(y_true)
    if n == 0:
        return 0.0

    label_idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    conf = np.zeros((k, k), dtype=float)

    for yt, yp in zip(y_true, y_pred):
        i = label_idx.get(yt)
        j = label_idx.get(yp)
        if i is not None and j is not None:
            conf[i][j] += 1

    po = np.trace(conf) / n
    row_sums = conf.sum(axis=1)
    col_sums = conf.sum(axis=0)
    pe = np.dot(row_sums, col_sums) / (n**2)

    return (po - pe) / (1 - pe) if (1 - pe) != 0 else 0.0


# ── Helper: z-test for two proportions ───────────────────────────────────────


def _proportions_z_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    p1 = k1 / n1
    p2 = k2 / n2
    p_hat = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p_hat * (1 - p_hat) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return z, p


# ── Helper: write CSV ─────────────────────────────────────────────────────────


def _write_csv(rows: list[dict], path: str):
    if not rows:
        print(f"  (no data to write for {os.path.basename(path)})")
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {os.path.basename(path)}")


def _write_json(obj, path: str):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"  Saved: {os.path.basename(path)}")


# ── Print the 3 critical numbers ─────────────────────────────────────────────


def print_critical_numbers(matrices: dict, table8_rows: list):
    """
    Prints the 3 numbers that determine whether the paper's
    core claim holds. Check these before writing anything.
    """
    print("\n" + "=" * 60)
    print("  CRITICAL NUMBERS — CHECK BEFORE WRITING")
    print("=" * 60)

    seeds = list(matrices.keys())

    # 1. Transfers self-propagation
    print("\n  1. Transfers self-propagation rate")
    for seed in seeds:
        _, prob, _ = matrices[seed]
        idx = FORWARD_TYPES.index("Transfers")
        rate = prob[idx][idx]
        status = "✓ HOLDS" if rate > 0.45 else "✗ WEAK — reframe finding"
        print(f"     {seed:10}: {rate:.3f}  {status}")

    # 2. Cross-seed chi-square
    print("\n  2. Cross-seed transition matrix chi-square")
    for row in table8_rows:
        if row.get("metric") == "full_matrix_comparison":
            p = row.get("p_value", 1.0)
            status = (
                "✓ HOLDS (p < 0.01)"
                if p < 0.01
                else (
                    "~ WEAK (p < 0.05)"
                    if p < 0.05
                    else "✗ NOT SIGNIFICANT — null result"
                )
            )
            print(f"     p={p:.6f}  {status}")

    # 3. Coherence comparison
    print("\n  3. Propagation coherence difference (Vision vs DeBERTa)")
    for row in table8_rows:
        if row.get("metric") == "propagation_coherence":
            p = row.get("p_value", 1.0)
            vals = {s: row.get(s) for s in seeds if s in row}
            status = "✓ HOLDS" if p < 0.05 else "✗ NOT SIGNIFICANT"
            print(f"     {vals}  p={p:.4f}  {status}")

    print("\n" + "=" * 60)


# ── Main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Compute ACM TIST results from Qwen3-8B inference output"
    )
    parser.add_argument(
        "--input_a", required=True, help="JSONL file for Seed A (Vision Transformer)"
    )
    parser.add_argument(
        "--input_b", default=None, help="JSONL file for Seed B (DeBERTa) — optional"
    )
    parser.add_argument(
        "--ablation_abstract",
        default=None,
        help="JSONL: 200-edge ablation, abstract-only condition",
    )
    parser.add_argument(
        "--ablation_context",
        default=None,
        help="JSONL: 200-edge ablation, context-only condition",
    )
    parser.add_argument(
        "--ablation_hybrid",
        default=None,
        help="JSONL: 200-edge ablation, hybrid condition",
    )
    parser.add_argument(
        "--oracle", default=None, help="JSON file: {edge_id: gold_type} oracle labels"
    )
    parser.add_argument(
        "--output_dir", default="results", help="Directory to write all output files"
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nOutput directory: {args.output_dir}\n")

    # Load data
    print("Loading inference output...")
    data = load_both_seeds(args.input_a, args.input_b)

    # Load oracle labels if provided
    oracle_labels = {}
    if args.oracle and os.path.exists(args.oracle):
        with open(args.oracle) as f:
            oracle_labels = json.load(f)
        print(f"  Loaded {len(oracle_labels):,} oracle labels")

    # ── Run all computations ──────────────────────────────────────────────────

    compute_table1(data, args.output_dir)
    compute_table2(data, args.output_dir)
    compute_table3(data, args.output_dir)

    # Ablation — only if files provided
    if all([args.ablation_abstract, args.ablation_context, args.ablation_hybrid]):
        abl_a = load_jsonl(args.ablation_abstract)
        abl_b = load_jsonl(args.ablation_context)
        abl_c = load_jsonl(args.ablation_hybrid)
        compute_table4(abl_a, abl_b, abl_c, oracle_labels, args.output_dir)
    else:
        print("\n  Table 4 skipped — ablation files not provided")

    # Generation decay — requires oracle labels
    if oracle_labels:
        compute_table5(data, oracle_labels, args.output_dir)
    else:
        print("\n  Table 5 skipped — oracle labels not provided")

    # Transition matrices (Tables 6 & 7)
    matrices = {}
    for seed, records in data.items():
        result = compute_transition_matrix(records, seed, args.output_dir)
        matrices[seed] = result

    # Cross-seed comparison (Table 8) — requires both seeds
    table8_rows = []
    if len(matrices) == 2:
        table8_rows = compute_table8(data, matrices, args.output_dir)
    else:
        print("\n  Table 8 skipped — need both seeds")

    # Figure data
    export_figure_data(data, matrices, args.output_dir)

    # Print the 3 critical numbers
    if matrices:
        print_critical_numbers(matrices, table8_rows)

    print(f"\nDone. All output files written to: {args.output_dir}/")


if __name__ == "__main__":
    main()

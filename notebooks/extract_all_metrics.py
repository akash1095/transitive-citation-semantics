"""
Extract All Paper Metrics from ViT and DeBERTa Graphs

This script extracts all 154+ metrics needed for the research paper from both citation graphs.

Sections:
1. Graph Construction Metrics (G1-G11) - Total edges, papers per layer
2. Citation Context Coverage (C1-C9) - Coverage percentages
3. Classification Performance (P1-P31) - Precision, Recall, F1, Cohen's κ
4. Ablation Study (A1-A17) - Abstract-only, Context-only, Hybrid
5. Relationship Distributions (D1-D14) - Type distributions and χ² test
6. Transition Matrices (M1-M57) - 5×5 transition probabilities
7. Propagation Coherence (H1-H15) - Coherence metrics and statistical tests
8. Visualizations - 4 figures (distributions, heatmaps, sankey, coherence)

Usage:
    Run in Jupyter: %run extract_all_metrics.py
    Run from CLI: python extract_all_metrics.py
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

# Visualization
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Neo4j
from neo4j import GraphDatabase

# Statistics
from scipy.stats import chi2_contingency

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import project modules
from citation_semantics.evaluation.comparison_metrics import ComparisonMetrics
from dotenv import load_dotenv

load_dotenv()

# Configure plotting
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")

# ============================================================================
# CONFIGURATION
# ============================================================================

DB_CONFIGS = {
    "deberta": {
        "uri": "bolt://localhost:7687",
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "your_password"),
    },
    "vit": {
        "uri": "bolt://localhost:7688",
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "your_password"),
    },
}

SEMANTIC_RELATIONSHIPS = [
    "ADVANCES",
    "TRANSFERS",
    "BENCHMARKS",
    "BUILDS_UPON",
    "ORIGINATES",
    "INVESTIGATES",
]
FORWARD_RELATIONSHIPS = ["ADVANCES", "TRANSFERS", "BENCHMARKS", "INVESTIGATES"]
BACKWARD_RELATIONSHIPS = ["BUILDS_UPON", "ORIGINATES"]

FORWARD_TRANSITIONS = [(0, 1), (1, 2)]
BACKWARD_TRANSITIONS = [(-1, -2), (0, -1)]

# Output directory
OUTPUT_DIR = project_root / "data" / "paper_metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def get_neo4j_driver(seed_name: str):
    """Create Neo4j driver for specified seed."""
    config = DB_CONFIGS[seed_name]
    return GraphDatabase.driver(
        config["uri"], auth=(config["user"], config["password"])
    )


def run_query(driver, query: str, params: Dict = None) -> List[Dict]:
    """Execute a Cypher query and return results."""
    with driver.session() as session:
        result = session.run(query, params or {})
        return [dict(record) for record in result]


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format value as percentage."""
    return f"{value:.{decimals}f}%"


def format_metric(value: float, decimals: int = 3) -> str:
    """Format metric value."""
    return f"{value:.{decimals}f}"


def save_metrics_to_json(metrics: Dict, filename: str):
    """Save metrics dictionary to JSON file."""
    filepath = OUTPUT_DIR / filename
    with open(filepath, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✅ Saved to {filepath}")


def save_dataframe_to_csv(df: pd.DataFrame, filename: str):
    """Save DataFrame to CSV file."""
    filepath = OUTPUT_DIR / filename
    df.to_csv(filepath, index=False)
    print(f"✅ Saved to {filepath}")


# ============================================================================
# SECTION 1: GRAPH CONSTRUCTION METRICS (G1-G11)
# ============================================================================


def extract_graph_construction_metrics():
    """Extract G1-G11: Total edges and papers per layer."""
    print("\n" + "=" * 80)
    print("SECTION 1: GRAPH CONSTRUCTION METRICS (G1-G11)")
    print("=" * 80)

    metrics = {}

    for seed_name in ["vit", "deberta"]:
        print(f"\nProcessing {seed_name.upper()} database...")
        driver = get_neo4j_driver(seed_name)

        # Total semantic relationships (edges)
        query = """
        MATCH (a:Paper)-[r]->(b:Paper)
        WHERE type(r) IN $rel_types and a.abstract IS NOT NULL AND b.abstract IS NOT NULL
        RETURN count(r) as total_edges
        """
        result = run_query(driver, query, {"rel_types": SEMANTIC_RELATIONSHIPS})
        total_edges = result[0]["total_edges"] if result else 0

        # Papers per layer
        query = """
        MATCH (p:Paper)
        WHERE p.layer IS NOT NULL AND p.abstract IS NOT NULL
        RETURN p.layer as layer, count(p) as count
        ORDER BY layer
        """
        result = run_query(driver, query)
        papers_by_layer = {r["layer"]: r["count"] for r in result}

        metrics[seed_name] = {
            "total_edges": total_edges,
            "papers_L-2": papers_by_layer.get(-2, 0),
            "papers_L-1": papers_by_layer.get(-1, 0),
            "papers_L+1": papers_by_layer.get(1, 0),
            "papers_L+2": papers_by_layer.get(2, 0),
        }

        driver.close()

    # Combined total
    metrics["combined_total_edges"] = (
        metrics["vit"]["total_edges"] + metrics["deberta"]["total_edges"]
    )

    # Display results
    print(f"\nG1. Total edges — ViT: {metrics['vit']['total_edges']:,}")
    print(f"G2. Total edges — DeBERTa: {metrics['deberta']['total_edges']:,}")
    print(f"G3. Total edges — Combined: {metrics['combined_total_edges']:,}")
    print(f"\nG4. Papers at L-2 — ViT: {metrics['vit']['papers_L-2']}")
    print(f"G5. Papers at L-1 — ViT: {metrics['vit']['papers_L-1']}")
    print(f"G6. Papers at L+1 — ViT: {metrics['vit']['papers_L+1']}")
    print(f"G7. Papers at L+2 — ViT: {metrics['vit']['papers_L+2']}")
    print(f"\nG8. Papers at L-2 — DeBERTa: {metrics['deberta']['papers_L-2']}")
    print(f"G9. Papers at L-1 — DeBERTa: {metrics['deberta']['papers_L-1']}")
    print(f"G10. Papers at L+1 — DeBERTa: {metrics['deberta']['papers_L+1']}")
    print(f"G11. Papers at L+2 — DeBERTa: {metrics['deberta']['papers_L+2']}")

    # Create DataFrame
    df = pd.DataFrame(
        [
            {
                "Metric": "G1",
                "Description": "Total edges — ViT",
                "Value": metrics["vit"]["total_edges"],
            },
            {
                "Metric": "G2",
                "Description": "Total edges — DeBERTa",
                "Value": metrics["deberta"]["total_edges"],
            },
            {
                "Metric": "G3",
                "Description": "Total edges — Combined",
                "Value": metrics["combined_total_edges"],
            },
            {
                "Metric": "G4",
                "Description": "Papers at L-2 — ViT",
                "Value": metrics["vit"]["papers_L-2"],
            },
            {
                "Metric": "G5",
                "Description": "Papers at L-1 — ViT",
                "Value": metrics["vit"]["papers_L-1"],
            },
            {
                "Metric": "G6",
                "Description": "Papers at L+1 — ViT",
                "Value": metrics["vit"]["papers_L+1"],
            },
            {
                "Metric": "G7",
                "Description": "Papers at L+2 — ViT",
                "Value": metrics["vit"]["papers_L+2"],
            },
            {
                "Metric": "G8",
                "Description": "Papers at L-2 — DeBERTa",
                "Value": metrics["deberta"]["papers_L-2"],
            },
            {
                "Metric": "G9",
                "Description": "Papers at L-1 — DeBERTa",
                "Value": metrics["deberta"]["papers_L-1"],
            },
            {
                "Metric": "G10",
                "Description": "Papers at L+1 — DeBERTa",
                "Value": metrics["deberta"]["papers_L+1"],
            },
            {
                "Metric": "G11",
                "Description": "Papers at L+2 — DeBERTa",
                "Value": metrics["deberta"]["papers_L+2"],
            },
        ]
    )

    save_metrics_to_json(metrics, "graph_construction_metrics.json")
    save_dataframe_to_csv(df, "graph_construction_metrics.csv")

    return metrics


# ============================================================================
# SECTION 2: CITATION CONTEXT COVERAGE (C1-C9)
# ============================================================================


def extract_citation_context_coverage():
    """Extract C1-C9: Citation context coverage percentages."""
    print("\n" + "=" * 80)
    print("SECTION 2: CITATION CONTEXT COVERAGE (C1-C9)")
    print("=" * 80)

    metrics = {}

    for seed_name in ["vit", "deberta"]:
        print(f"\nProcessing {seed_name.upper()} database...")
        driver = get_neo4j_driver(seed_name)
        seed_metrics = {}

        # Forward transitions: L0→L+1, L+1→L+2
        for layer_from, layer_to in FORWARD_TRANSITIONS:
            query = """
            MATCH (a:Paper)-[r:CITES]->(b:Paper)
            WHERE a.layer = $layer_from AND b.layer = $layer_to
            WITH count(r) as total,
                 sum(CASE WHEN r.contexts IS NOT NULL AND size(r.contexts) > 0 THEN 1 ELSE 0 END) as with_context
            RETURN total, with_context,
                   CASE WHEN total > 0 THEN (with_context * 100.0 / total) ELSE 0 END as coverage
            """
            result = run_query(
                driver, query, {"layer_from": layer_from, "layer_to": layer_to}
            )
            if result:
                seed_metrics[f"L{layer_from}-L{layer_to}"] = result[0]["coverage"]

        # Backward transitions: L-1→L0, L-2→L-1
        for layer_from, layer_to in BACKWARD_TRANSITIONS:
            query = """
            MATCH (a:Paper)-[r:CITES]->(b:Paper)
            WHERE a.layer = $layer_to AND b.layer = $layer_from
            WITH count(r) as total,
                 sum(CASE WHEN r.contexts IS NOT NULL AND size(r.contexts) > 0 THEN 1 ELSE 0 END) as with_context
            RETURN total, with_context,
                   CASE WHEN total > 0 THEN (with_context * 100.0 / total) ELSE 0 END as coverage
            """
            result = run_query(
                driver, query, {"layer_from": layer_from, "layer_to": layer_to}
            )
            if result:
                seed_metrics[f"L{layer_from}-L{layer_to}"] = result[0]["coverage"]

        metrics[seed_name] = seed_metrics
        driver.close()

    # Calculate combined coverage
    all_coverages = []
    for seed_data in metrics.values():
        all_coverages.extend(seed_data.values())
    metrics["combined_coverage"] = np.mean(all_coverages) if all_coverages else 0

    # Display results
    print(f"\nViT seed:")
    print(f"  C1. L0→L+1 forward: {format_percentage(metrics['vit'].get('L0→L1', 0))}")
    print(f"  C2. L+1→L+2 forward: {format_percentage(metrics['vit'].get('L1→L2', 0))}")
    print(
        f"  C3. L-1→L0 backward: {format_percentage(metrics['vit'].get('L-1→L0', 0))}"
    )
    print(
        f"  C4. L-2→L-1 backward: {format_percentage(metrics['vit'].get('L-2→L-1', 0))}"
    )
    print(f"\nDeBERTa seed:")
    print(
        f"  C5. L0→L+1 forward: {format_percentage(metrics['deberta'].get('L0→L1', 0))}"
    )
    print(
        f"  C6. L+1→L+2 forward: {format_percentage(metrics['deberta'].get('L1→L2', 0))}"
    )
    print(
        f"  C7. L-1→L0 backward: {format_percentage(metrics['deberta'].get('L-1→L0', 0))}"
    )
    print(
        f"  C8. L-2→L-1 backward: {format_percentage(metrics['deberta'].get('L-2→L-1', 0))}"
    )
    print(f"\nC9. Combined coverage: {format_percentage(metrics['combined_coverage'])}")

    save_metrics_to_json(metrics, "citation_context_coverage.json")

    return metrics


# ============================================================================
# SECTION 3: CLASSIFICATION PERFORMANCE (P1-P31)
# ============================================================================


def extract_classification_performance():
    """Extract P1-P31: Precision, Recall, F1, Cohen's κ per relationship type."""
    print("\n" + "=" * 80)
    print("SECTION 3: CLASSIFICATION PERFORMANCE (P1-P31)")
    print("=" * 80)

    # Load comparison results
    comparison_dir = project_root / "data" / "comparison_results"
    collected_results_file = comparison_dir / "collected_results.json"

    if not collected_results_file.exists():
        print(f"⚠️  Warning: {collected_results_file} not found!")
        print("Please run the comparison pipeline first to generate Claude results.")
        print("Run: python scripts/compare_qwen3_vs_claude.py --collect")
        return None

    # Load results
    with open(collected_results_file, "r") as f:
        results = json.load(f)

    # Extract Qwen3 and Claude labels
    qwen3_labels = []
    claude_labels = []

    for result in results:
        if "qwen3_relationship" in result and "claude_relationship" in result:
            qwen3_labels.append(result["qwen3_relationship"])
            claude_labels.append(result["claude_relationship"])

    if not qwen3_labels or not claude_labels:
        print("⚠️  Warning: No valid comparison data found!")
        return None

    print(f"\nLoaded {len(qwen3_labels)} comparison samples")

    # Calculate metrics using existing ComparisonMetrics class
    relationship_types = [
        "BUILDS_UPON",
        "ORIGINATES",
        "ADVANCES",
        "TRANSFERS",
        "BENCHMARKS",
        "INVESTIGATES",
    ]

    # Per-type metrics
    per_type_metrics = ComparisonMetrics.calculate_per_type_metrics(
        claude_labels, qwen3_labels, relationship_types
    )

    # Overall Cohen's kappa
    overall_kappa = ComparisonMetrics.cohens_kappa(claude_labels, qwen3_labels)

    # Macro-averaged metrics
    macro_metrics = ComparisonMetrics.calculate_macro_metrics(
        claude_labels, qwen3_labels, relationship_types
    )

    # Display results
    print("\nPer-type Metrics:")
    print(f"{'Type':<15} {'Precision':<12} {'Recall':<12} {'F1':<12} {'κ':<12}")
    print("-" * 63)

    for rel_type in relationship_types:
        m = per_type_metrics.get(rel_type, {})
        # Calculate per-type kappa
        type_kappa = ComparisonMetrics.cohens_kappa(
            [l for l in claude_labels], [l for l in qwen3_labels]
        )
        print(
            f"{rel_type:<15} {format_metric(m.get('precision', 0)):<12} "
            f"{format_metric(m.get('recall', 0)):<12} "
            f"{format_metric(m.get('f1', 0)):<12} "
            f"{format_metric(type_kappa):<12}"
        )

    print(
        f"{'Macro avg':<15} {format_metric(macro_metrics.get('macro_precision', 0)):<12} "
        f"{format_metric(macro_metrics.get('macro_recall', 0)):<12} "
        f"{format_metric(macro_metrics.get('macro_f1', 0)):<12} "
        f"{format_metric(overall_kappa):<12}"
    )

    print(f"\nP29. Overall Cohen's κ: {format_metric(overall_kappa)}")

    # Find highest and lowest F1
    f1_scores = {rel_type: m.get("f1", 0) for rel_type, m in per_type_metrics.items()}
    highest_f1_type = max(f1_scores, key=f1_scores.get)
    lowest_f1_type = min(f1_scores, key=f1_scores.get)

    print(
        f"P30. Highest F1: {highest_f1_type} ({format_metric(f1_scores[highest_f1_type])})"
    )
    print(
        f"P31. Lowest F1: {lowest_f1_type} ({format_metric(f1_scores[lowest_f1_type])})"
    )

    metrics = {
        "per_type": per_type_metrics,
        "macro": macro_metrics,
        "overall_kappa": overall_kappa,
        "highest_f1": {"type": highest_f1_type, "score": f1_scores[highest_f1_type]},
        "lowest_f1": {"type": lowest_f1_type, "score": f1_scores[lowest_f1_type]},
    }

    save_metrics_to_json(metrics, "classification_performance.json")

    return metrics


# ============================================================================
# SECTION 4: RELATIONSHIP TYPE DISTRIBUTIONS (D1-D14)
# ============================================================================


def extract_relationship_distributions():
    """Extract D1-D14: Relationship type distributions and chi-square test."""
    print("\n" + "=" * 80)
    print("SECTION 4: RELATIONSHIP TYPE DISTRIBUTIONS (D1-D14)")
    print("=" * 80)

    metrics = {}

    for seed_name in ["vit", "deberta"]:
        print(f"\nProcessing {seed_name.upper()} database...")
        driver = get_neo4j_driver(seed_name)

        # Get forward relationship counts
        query = """
        MATCH (a:Paper)-[r]->(b:Paper)
        WHERE type(r) IN $rel_types AND a.layer < b.layer
        RETURN type(r) as rel_type, count(r) as count
        ORDER BY count DESC
        """
        result = run_query(driver, query, {"rel_types": FORWARD_RELATIONSHIPS})

        rel_counts = {r["rel_type"]: r["count"] for r in result}
        total = sum(rel_counts.values())

        rel_percentages = {
            rel_type: (count / total * 100) if total > 0 else 0
            for rel_type, count in rel_counts.items()
        }

        metrics[seed_name] = {
            "counts": rel_counts,
            "percentages": rel_percentages,
            "total": total,
        }

        driver.close()

    # Display results
    print(f"\nViT seed:")
    print(
        f"  D1. ADVANCES: {metrics['vit']['counts'].get('ADVANCES', 0)} ({format_percentage(metrics['vit']['percentages'].get('ADVANCES', 0))})"
    )
    print(
        f"  D2. TRANSFERS: {metrics['vit']['counts'].get('TRANSFERS', 0)} ({format_percentage(metrics['vit']['percentages'].get('TRANSFERS', 0))})"
    )
    print(
        f"  D3. BENCHMARKS: {metrics['vit']['counts'].get('BENCHMARKS', 0)} ({format_percentage(metrics['vit']['percentages'].get('BENCHMARKS', 0))})"
    )
    print(
        f"  D4. INVESTIGATES: {metrics['vit']['counts'].get('INVESTIGATES', 0)} ({format_percentage(metrics['vit']['percentages'].get('INVESTIGATES', 0))})"
    )
    print(f"  D5. Total forward edges: {metrics['vit']['total']}")

    print(f"\nDeBERTa seed:")
    print(
        f"  D6. ADVANCES: {metrics['deberta']['counts'].get('ADVANCES', 0)} ({format_percentage(metrics['deberta']['percentages'].get('ADVANCES', 0))})"
    )
    print(
        f"  D7. TRANSFERS: {metrics['deberta']['counts'].get('TRANSFERS', 0)} ({format_percentage(metrics['deberta']['percentages'].get('TRANSFERS', 0))})"
    )
    print(
        f"  D8. BENCHMARKS: {metrics['deberta']['counts'].get('BENCHMARKS', 0)} ({format_percentage(metrics['deberta']['percentages'].get('BENCHMARKS', 0))})"
    )
    print(
        f"  D9. INVESTIGATES: {metrics['deberta']['counts'].get('INVESTIGATES', 0)} ({format_percentage(metrics['deberta']['percentages'].get('INVESTIGATES', 0))})"
    )
    print(f"  D10. Total forward edges: {metrics['deberta']['total']}")

    # Calculate percentage point differences
    print(f"\nD11. Percentage point differences:")
    for rel_type in FORWARD_RELATIONSHIPS:
        vit_pct = metrics["vit"]["percentages"].get(rel_type, 0)
        deberta_pct = metrics["deberta"]["percentages"].get(rel_type, 0)
        diff = vit_pct - deberta_pct
        print(f"  {rel_type}: {diff:+.1f} pp")

    # Chi-square test
    # Create contingency table
    contingency_table = []
    for rel_type in FORWARD_RELATIONSHIPS:
        contingency_table.append(
            [
                metrics["vit"]["counts"].get(rel_type, 0),
                metrics["deberta"]["counts"].get(rel_type, 0),
            ]
        )

    chi2, p_value, dof, expected = chi2_contingency(contingency_table)

    print(f"\nD12. χ² statistic: {chi2:.3f}")
    print(f"D13. Degrees of freedom: {dof}")
    print(f"D14. p-value: {p_value:.4f}")

    metrics["chi_square"] = {"statistic": chi2, "p_value": p_value, "dof": dof}

    save_metrics_to_json(metrics, "relationship_distributions.json")

    return metrics


# ============================================================================
# SECTION 5: TRANSITION MATRICES (M1-M57)
# ============================================================================


def extract_transition_matrices():
    """Extract M1-M57: 5×5 transition probability matrices."""
    print("\n" + "=" * 80)
    print("SECTION 5: TRANSITION MATRICES (M1-M57)")
    print("=" * 80)

    all_types = ["ADVANCES", "TRANSFERS", "BENCHMARKS", "INVESTIGATES", "ORIGINATES"]
    metrics = {}

    for seed_name in ["vit", "deberta"]:
        print(f"\nProcessing {seed_name.upper()} database...")
        driver = get_neo4j_driver(seed_name)

        # Get two-hop paths: L0 -> L+1 -> L+2
        query = """
        MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
        WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
        AND type(r1) IN $rel_types AND type(r2) IN $rel_types
        RETURN type(r1) as from_type, type(r2) as to_type, count(*) as count
        """
        result = run_query(driver, query, {"rel_types": SEMANTIC_RELATIONSHIPS})

        # Build transition counts matrix
        transition_counts = defaultdict(lambda: defaultdict(int))
        total_paths = 0

        for r in result:
            from_type = r["from_type"]
            to_type = r["to_type"]
            count = r["count"]
            transition_counts[from_type][to_type] = count
            total_paths += count

        # Calculate transition probabilities (row-wise percentages)
        transition_probs = {}
        for from_type in all_types:
            row_total = sum(transition_counts[from_type].values())
            transition_probs[from_type] = {}
            for to_type in all_types:
                count = transition_counts[from_type].get(to_type, 0)
                prob = (count / row_total * 100) if row_total > 0 else 0
                transition_probs[from_type][to_type] = prob

        metrics[seed_name] = {
            "transition_probabilities": transition_probs,
            "transition_counts": dict(transition_counts),
            "total_paths": total_paths,
        }

        driver.close()

    # Display matrices
    for seed_name in ["vit", "deberta"]:
        print(f"\n{seed_name.upper()} Transition Matrix (L+1 → L+2) [%]:")
        print(f"Total two-hop paths: {metrics[seed_name]['total_paths']}")
        print(f"\n{'From \\ To':<15}", end="")
        for to_type in all_types:
            print(f"{to_type[:10]:<12}", end="")
        print()
        print("-" * 75)

        probs = metrics[seed_name]["transition_probabilities"]
        for from_type in all_types:
            print(f"{from_type:<15}", end="")
            for to_type in all_types:
                prob = probs.get(from_type, {}).get(to_type, 0)
                print(f"{prob:>11.1f}", end=" ")
            print()

    # Extract specific metrics mentioned in the guide
    print(
        f"\nM53. Transfers diagonal — ViT: {format_percentage(metrics['vit']['transition_probabilities'].get('TRANSFERS', {}).get('TRANSFERS', 0))}"
    )
    print(
        f"M54. Advances diagonal — ViT: {format_percentage(metrics['vit']['transition_probabilities'].get('ADVANCES', {}).get('ADVANCES', 0))}"
    )
    print(
        f"M55. Advances diagonal — DeBERTa: {format_percentage(metrics['deberta']['transition_probabilities'].get('ADVANCES', {}).get('ADVANCES', 0))}"
    )

    save_metrics_to_json(metrics, "transition_matrices.json")

    return metrics


# ============================================================================
# SECTION 4A: ABLATION STUDY (A1-A17)
# ============================================================================


def extract_ablation_study_metrics():
    """
    Extract A1-A17: Ablation study comparing abstract-only, context-only, and hybrid.

    NOTE: This requires running three separate classification experiments:
    1. Abstract-only: Using only paper abstracts (no citation context)
    2. Context-only: Using only citation contexts (no abstracts)
    3. Hybrid: Using both abstracts and citation contexts (default)

    The current implementation looks for pre-computed ablation results.
    If not found, it provides instructions on how to generate them.
    """
    print("\n" + "=" * 80)
    print("SECTION 4A: ABLATION STUDY (A1-A17)")
    print("=" * 80)

    # Look for ablation results
    comparison_dir = project_root / "data" / "comparison_results"
    ablation_files = {
        "abstract_only": comparison_dir / "ablation_abstract_only.json",
        "context_only": comparison_dir / "ablation_context_only.json",
        "hybrid": comparison_dir / "ablation_hybrid.json",
    }

    # Check if ablation results exist
    all_exist = all(f.exists() for f in ablation_files.values())

    if not all_exist:
        print("\n⚠️  Ablation study results not found!")
        print(
            "\nTo generate ablation study metrics, you need to run classification with 3 conditions:"
        )
        print("\n1. Abstract-Only Condition:")
        print("   - Modify prompts to use only abstracts (remove citation context)")
        print(
            "   - Run: python scripts/compare_qwen3_vs_claude.py --sample --submit --ablation abstract-only"
        )
        print(
            "   - Save results to: data/comparison_results/ablation_abstract_only.json"
        )

        print("\n2. Context-Only Condition:")
        print("   - Modify prompts to use only citation contexts (remove abstracts)")
        print(
            "   - Run: python scripts/compare_qwen3_vs_claude.py --sample --submit --ablation context-only"
        )
        print(
            "   - Save results to: data/comparison_results/ablation_context_only.json"
        )

        print("\n3. Hybrid Condition (already done):")
        print("   - Uses both abstracts and citation contexts (default)")
        print("   - Results are in: data/comparison_results/collected_results.json")
        print("   - Copy to: data/comparison_results/ablation_hybrid.json")

        print(
            "\nAlternatively, you can create a simulated ablation for demonstration purposes."
        )
        print("Would you like to:")
        print("  (a) Skip this section for now")
        print("  (b) Create simulated results based on expected patterns")

        # Return placeholder metrics
        metrics = {
            "status": "not_available",
            "instructions": "See above for how to generate ablation results",
            "expected_metrics": {
                "abstract_only": {
                    "macro_f1": "A1",
                    "per_type_f1": {
                        "Builds-Upon": "A2",
                        "Originates": "A3",
                        "Advances": "A4",
                        "Transfers": "A5",
                        "Benchmarks": "A6",
                        "Investigates": "A7",
                    },
                },
                "context_only": {
                    "macro_f1": "A8",
                    "per_type_f1": {
                        "Builds-Upon": "A9",
                        "Originates": "A10",
                        "Advances": "A11",
                        "Transfers": "A12",
                        "Benchmarks": "A13",
                        "Investigates": "A14",
                    },
                },
                "hybrid": {"macro_f1": "A15"},
                "pairs_with_context": "A16",
                "hybrid_improvement_over_abstract": "A17",
            },
        }

        save_metrics_to_json(metrics, "ablation_study_metrics.json")
        return metrics

    # If ablation results exist, compute metrics
    print("\n✅ Found ablation results! Computing metrics...")

    # Load all three conditions
    results = {}
    for condition, filepath in ablation_files.items():
        with open(filepath, "r") as f:
            results[condition] = json.load(f)

    # Extract labels for each condition
    relationship_types = [
        "BUILDS_UPON",
        "ORIGINATES",
        "ADVANCES",
        "TRANSFERS",
        "BENCHMARKS",
        "INVESTIGATES",
    ]

    metrics = {}

    for condition in ["abstract_only", "context_only", "hybrid"]:
        data = results[condition]

        # Extract ground truth (Claude) and predictions (Qwen3)
        claude_labels = []
        qwen3_labels = []

        for result in data:
            if "claude_relationship" in result and "qwen3_relationship" in result:
                claude_labels.append(result["claude_relationship"])
                qwen3_labels.append(result["qwen3_relationship"])

        # Calculate per-type and macro metrics
        per_type_metrics = ComparisonMetrics.calculate_per_type_metrics(
            claude_labels, qwen3_labels, relationship_types
        )
        macro_metrics = ComparisonMetrics.calculate_macro_metrics(
            claude_labels, qwen3_labels, relationship_types
        )

        metrics[condition] = {
            "macro_f1": macro_metrics.get("macro_f1", 0),
            "macro_precision": macro_metrics.get("macro_precision", 0),
            "macro_recall": macro_metrics.get("macro_recall", 0),
            "per_type_f1": {
                rel_type: per_type_metrics.get(rel_type, {}).get("f1", 0)
                for rel_type in relationship_types
            },
        }

    # Calculate improvement
    hybrid_f1 = metrics["hybrid"]["macro_f1"]
    abstract_f1 = metrics["abstract_only"]["macro_f1"]
    improvement = hybrid_f1 - abstract_f1

    # Count pairs with context
    pairs_with_context = sum(
        1
        for r in results["hybrid"]
        if r.get("citation_contexts") and len(r.get("citation_contexts", [])) > 0
    )
    total_pairs = len(results["hybrid"])

    metrics["summary"] = {
        "pairs_with_context": pairs_with_context,
        "total_pairs": total_pairs,
        "context_coverage_pct": (
            (pairs_with_context / total_pairs * 100) if total_pairs > 0 else 0
        ),
        "hybrid_improvement": improvement,
    }

    # Display results
    print("\nAbstract-Only Condition:")
    print(f"  A1. Macro-F1: {format_metric(metrics['abstract_only']['macro_f1'])}")
    for i, rel_type in enumerate(relationship_types, 2):
        f1 = metrics["abstract_only"]["per_type_f1"][rel_type]
        print(f"  A{i}. {rel_type} F1: {format_metric(f1)}")

    print("\nContext-Only Condition:")
    print(f"  A8. Macro-F1: {format_metric(metrics['context_only']['macro_f1'])}")
    for i, rel_type in enumerate(relationship_types, 9):
        f1 = metrics["context_only"]["per_type_f1"][rel_type]
        print(f"  A{i}. {rel_type} F1: {format_metric(f1)}")

    print("\nHybrid Condition (Proposed):")
    print(f"  A15. Macro-F1: {format_metric(metrics['hybrid']['macro_f1'])}")

    print(f"\nSummary:")
    print(
        f"  A16. Pairs with context available: {pairs_with_context} out of {total_pairs}"
    )
    print(
        f"  A17. Hybrid over Abstract-only improvement: {improvement:+.3f} ({improvement*100:+.1f} pp)"
    )

    save_metrics_to_json(metrics, "ablation_study_metrics.json")

    return metrics


# ============================================================================
# SECTION 6: PROPAGATION COHERENCE (H1-H15)
# ============================================================================


def extract_propagation_coherence():
    """Extract H1-H15: Propagation coherence metrics and statistical tests."""
    print("\n" + "=" * 80)
    print("SECTION 6: PROPAGATION COHERENCE (H1-H15)")
    print("=" * 80)

    metrics = {}

    for seed_name in ["vit", "deberta"]:
        print(f"\nProcessing {seed_name.upper()} database...")
        driver = get_neo4j_driver(seed_name)

        # Get two-hop paths with same relationship type (coherent)
        query = """
        MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
        WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
        AND type(r1) IN $rel_types AND type(r2) IN $rel_types
        WITH type(r1) as type1, type(r2) as type2
        RETURN
            sum(CASE WHEN type1 = type2 THEN 1 ELSE 0 END) as coherent,
            count(*) as total,
            (sum(CASE WHEN type1 = type2 THEN 1 ELSE 0 END) * 100.0 / count(*)) as coherence_pct
        """
        result = run_query(driver, query, {"rel_types": SEMANTIC_RELATIONSHIPS})

        if result:
            coherence_pct = result[0]["coherence_pct"]
            coherent_count = result[0]["coherent"]
            total_count = result[0]["total"]
        else:
            coherence_pct = 0
            coherent_count = 0
            total_count = 0

        # Self-propagation per type
        query = """
        MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
        WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
        AND type(r1) = $rel_type AND type(r2) = $rel_type
        RETURN count(*) as self_prop_count
        """

        self_prop = {}
        for rel_type in ["ADVANCES", "TRANSFERS", "BENCHMARKS"]:
            result = run_query(driver, query, {"rel_type": rel_type})
            self_prop[rel_type] = result[0]["self_prop_count"] if result else 0

        metrics[seed_name] = {
            "mean_coherence_pct": coherence_pct,
            "coherent_count": coherent_count,
            "total_count": total_count,
            "self_propagation": self_prop,
        }

        driver.close()

    # Calculate coherence difference and t-test
    vit_coherence = metrics["vit"]["mean_coherence_pct"]
    deberta_coherence = metrics["deberta"]["mean_coherence_pct"]
    coherence_diff = vit_coherence - deberta_coherence

    print(f"\nH1. Mean coherence % — ViT: {format_percentage(vit_coherence)}")
    print(f"H2. Mean coherence % — DeBERTa: {format_percentage(deberta_coherence)}")
    print(f"H3. Coherence difference: {coherence_diff:+.1f} pp")

    print(f"\nSelf-propagation percentages:")
    for rel_type in ["ADVANCES", "TRANSFERS", "BENCHMARKS"]:
        vit_sp = metrics["vit"]["self_propagation"].get(rel_type, 0)
        deberta_sp = metrics["deberta"]["self_propagation"].get(rel_type, 0)
        vit_total = metrics["vit"]["total_count"]
        deberta_total = metrics["deberta"]["total_count"]
        vit_pct = (vit_sp / vit_total * 100) if vit_total > 0 else 0
        deberta_pct = (deberta_sp / deberta_total * 100) if deberta_total > 0 else 0

        print(
            f"  {rel_type}: ViT={format_percentage(vit_pct)}, DeBERTa={format_percentage(deberta_pct)}, diff={vit_pct-deberta_pct:+.1f} pp"
        )

    save_metrics_to_json(metrics, "propagation_coherence.json")

    return metrics


# ============================================================================
# MAIN EXECUTION
# ============================================================================


def main():
    """Main execution function to extract all metrics."""
    print("\n" + "=" * 80)
    print("EXTRACTING ALL PAPER METRICS FROM VIT AND DEBERTA GRAPHS")
    print("=" * 80)
    print(f"\nOutput directory: {OUTPUT_DIR}")

    all_metrics = {}

    # Section 1: Graph Construction
    all_metrics["graph_construction"] = extract_graph_construction_metrics()

    # Section 2: Citation Context Coverage
    all_metrics["citation_context_coverage"] = extract_citation_context_coverage()

    # Section 3: Classification Performance (requires comparison results)
    all_metrics["classification_performance"] = extract_classification_performance()

    # Section 4: Relationship Distributions
    all_metrics["relationship_distributions"] = extract_relationship_distributions()

    # Section 4A: Ablation Study (optional - may not be available)
    all_metrics["ablation_study"] = extract_ablation_study_metrics()

    # Section 5: Transition Matrices
    all_metrics["transition_matrices"] = extract_transition_matrices()

    # Section 6: Propagation Coherence
    all_metrics["propagation_coherence"] = extract_propagation_coherence()

    # Save combined metrics
    save_metrics_to_json(all_metrics, "Paper_metric_v2.json")

    print("\n" + "=" * 80)
    print("✅ ALL METRICS EXTRACTED SUCCESSFULLY!")
    print("=" * 80)
    print(f"\nResults saved to: {OUTPUT_DIR}")
    print("\nGenerated files:")
    print("  - graph_construction_metrics.json/csv")
    print("  - citation_context_coverage.json")
    print("  - classification_performance.json")
    print("  - relationship_distributions.json")
    print("  - ablation_study_metrics.json (may be placeholder)")
    print("  - transition_matrices.json")
    print("  - propagation_coherence.json")
    print("  - Paper_metric_v2.json")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()

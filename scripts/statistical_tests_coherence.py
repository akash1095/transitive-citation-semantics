"""
Statistical Tests for Coherence and Self-Propagation

This script implements the seven statistical tests (S2-S7) described in the research paper:
- Type 1: t-test on overall coherence (S2, S3, S7)
- Type 2: z-tests on self-propagation rates for Advances, Transfers, Benchmarks (S4, S5, S6)

Tests ViT vs DeBERTa citation propagation patterns.
"""

import os
import json
from typing import Dict, List, Tuple
from collections import defaultdict
from datetime import datetime
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from neo4j import GraphDatabase
from loguru import logger
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Database configurations
DB_CONFIGS = {
    "vit": {
        "uri": "bolt://localhost:7688",
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "your_password"),
        "name": "Vision Transformer (ViT)"
    },
    "deberta": {
        "uri": "bolt://localhost:7687",
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "your_password"),
        "name": "DeBERTa"
    }
}

# Forward relationship types for transition analysis
FORWARD_TYPES = ["ADVANCES", "TRANSFERS", "BENCHMARKS", "INVESTIGATES"]
BACKWARD_TYPES = ["BUILDS_UPON", "ORIGINATES"]


def get_neo4j_driver(seed_name: str):
    """Create Neo4j driver for specified seed."""
    config = DB_CONFIGS[seed_name]
    return GraphDatabase.driver(config["uri"], auth=(config["user"], config["password"]))


def run_query(driver, query: str, params: Dict = None) -> List[Dict]:
    """Execute a Cypher query and return results."""
    with driver.session() as session:
        result = session.run(query, params or {})
        return [dict(record) for record in result]


def extract_transition_data(seed_name: str) -> Dict:
    """
    Extract two-hop path transition data from Neo4j for a given seed.
    
    Returns:
        Dict with transition counts and totals
    """
    logger.info(f"Extracting transition data for {seed_name.upper()}...")
    driver = get_neo4j_driver(seed_name)
    
    # Query: Get all two-hop paths L0 → L+1 → L+2 with relationship types
    query = """
    MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
    WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
    AND type(r1) IN $rel_types AND type(r2) IN $rel_types
    RETURN type(r1) as type_l1, type(r2) as type_l2, count(*) as count
    """
    
    results = run_query(driver, query, {"rel_types": FORWARD_TYPES})
    driver.close()
    
    # Build transition matrix
    transition_counts = defaultdict(lambda: defaultdict(int))
    total_paths = 0
    coherent_paths = 0
    
    for r in results:
        type_l1 = r["type_l1"]
        type_l2 = r["type_l2"]
        count = r["count"]
        
        transition_counts[type_l1][type_l2] = count
        total_paths += count
        
        # Count coherent paths (same type at L+1 and L+2)
        if type_l1 == type_l2:
            coherent_paths += count
    
    logger.info(f"  Total two-hop paths: {total_paths:,}")
    logger.info(f"  Coherent paths: {coherent_paths:,} ({coherent_paths/total_paths*100:.1f}%)")
    
    return {
        "transition_counts": dict(transition_counts),
        "total_paths": total_paths,
        "coherent_paths": coherent_paths,
        "coherence_rate": coherent_paths / total_paths if total_paths > 0 else 0
    }


def extract_backward_stats(seed_name: str) -> Dict:
    """
    Extract backward relationship statistics from Neo4j.

    Returns counts for L-1→L0 and L-2→L-1 backward relationships.
    """
    logger.info(f"Extracting backward statistics for {seed_name.upper()}...")
    driver = get_neo4j_driver(seed_name)

    stats = {
        "L_minus_1_to_L0": {},
        "L_minus_2_to_L_minus_1": {},
    }

    # L-1 → L0
    for rel_type in BACKWARD_TYPES:
        query = f"""
        MATCH (l_minus_1:Paper)-[r:{rel_type}]->(l0:Paper)
        WHERE l_minus_1.layer = -1 AND l0.layer = 0
        RETURN count(r) as count
        """
        results = run_query(driver, query)
        stats["L_minus_1_to_L0"][rel_type] = results[0]["count"] if results else 0

    # L-2 → L-1
    for rel_type in BACKWARD_TYPES:
        query = f"""
        MATCH (l_minus_2:Paper)-[r:{rel_type}]->(l_minus_1:Paper)
        WHERE l_minus_2.layer = -2 AND l_minus_1.layer = -1
        RETURN count(r) as count
        """
        results = run_query(driver, query)
        stats["L_minus_2_to_L_minus_1"][rel_type] = results[0]["count"] if results else 0

    driver.close()

    # Calculate totals and percentages
    total_L_minus_1_to_L0 = sum(stats["L_minus_1_to_L0"].values())
    total_L_minus_2_to_L_minus_1 = sum(stats["L_minus_2_to_L_minus_1"].values())

    stats["L_minus_1_to_L0_total"] = total_L_minus_1_to_L0
    stats["L_minus_2_to_L_minus_1_total"] = total_L_minus_2_to_L_minus_1

    # Calculate percentages
    stats["L_minus_1_to_L0_pct"] = {}
    stats["L_minus_2_to_L_minus_1_pct"] = {}

    for rel_type in BACKWARD_TYPES:
        if total_L_minus_1_to_L0 > 0:
            stats["L_minus_1_to_L0_pct"][rel_type] = (
                stats["L_minus_1_to_L0"][rel_type] / total_L_minus_1_to_L0 * 100
            )
        else:
            stats["L_minus_1_to_L0_pct"][rel_type] = 0.0

        if total_L_minus_2_to_L_minus_1 > 0:
            stats["L_minus_2_to_L_minus_1_pct"][rel_type] = (
                stats["L_minus_2_to_L_minus_1"][rel_type] / total_L_minus_2_to_L_minus_1 * 100
            )
        else:
            stats["L_minus_2_to_L_minus_1_pct"][rel_type] = 0.0

    # Determine dominant type for each layer transition
    if total_L_minus_1_to_L0 > 0:
        dominant_L_minus_1_to_L0 = max(stats["L_minus_1_to_L0"].items(), key=lambda x: x[1])
        stats["dominant_L_minus_1_to_L0"] = dominant_L_minus_1_to_L0[0]
    else:
        stats["dominant_L_minus_1_to_L0"] = None

    if total_L_minus_2_to_L_minus_1 > 0:
        dominant_L_minus_2_to_L_minus_1 = max(stats["L_minus_2_to_L_minus_1"].items(), key=lambda x: x[1])
        stats["dominant_L_minus_2_to_L_minus_1"] = dominant_L_minus_2_to_L_minus_1[0]
    else:
        stats["dominant_L_minus_2_to_L_minus_1"] = None

    logger.info(f"  L-1→L0: {total_L_minus_1_to_L0:,} total")
    logger.info(f"  L-2→L-1: {total_L_minus_2_to_L_minus_1:,} total")

    return stats


def compute_type_totals(transition_counts: Dict) -> Dict[str, int]:
    """Compute total outgoing transitions for each type."""
    totals = {}
    for from_type, to_dict in transition_counts.items():
        totals[from_type] = sum(to_dict.values())
    return totals


def perform_coherence_ttest(vit_data: Dict, deb_data: Dict) -> Dict:
    """
    Perform t-test on overall coherence rates (S2, S3, S7).
    
    Tests whether ViT coherence (30.7%) differs significantly from DeBERTa coherence (30.2%).
    """
    logger.info("\n" + "="*80)
    logger.info("TEST S2/S3/S7: Two-Sample t-test on Overall Coherence")
    logger.info("="*80)
    
    # Create binary arrays: 1 for coherent paths, 0 for non-coherent
    vit_coherent = vit_data["coherent_paths"]
    vit_total = vit_data["total_paths"]
    deb_coherent = deb_data["coherent_paths"]
    deb_total = deb_data["total_paths"]
    
    # Build binary arrays
    vit_array = [1] * vit_coherent + [0] * (vit_total - vit_coherent)
    deb_array = [1] * deb_coherent + [0] * (deb_total - deb_coherent)
    
    # Perform t-test
    t_stat, p_value = stats.ttest_ind(vit_array, deb_array)
    
    vit_rate = vit_coherent / vit_total * 100
    deb_rate = deb_coherent / deb_total * 100
    diff = vit_rate - deb_rate
    
    logger.info(f"\nViT coherence:     {vit_coherent:,}/{vit_total:,} = {vit_rate:.1f}%")
    logger.info(f"DeBERTa coherence: {deb_coherent:,}/{deb_total:,} = {deb_rate:.1f}%")
    logger.info(f"Difference:        {diff:+.1f} percentage points")
    logger.info(f"\nt-statistic: {t_stat:.3f}")
    logger.info(f"p-value:     {p_value:.4f}")
    
    if p_value < 0.05:
        logger.info("✓ SIGNIFICANT (p < 0.05)")
    else:
        logger.info("✗ NOT SIGNIFICANT (p ≥ 0.05) — Null result")
        logger.info("  Interpretation: The two domains do not differ in overall coherence.")
    
    return {
        "test": "t-test",
        "metric": "overall_coherence",
        "vit_rate": vit_rate,
        "vit_n": vit_total,
        "deb_rate": deb_rate,
        "deb_n": deb_total,
        "difference_pp": diff,
        "t_statistic": t_stat,
        "p_value": p_value,
        "significant": p_value < 0.05
    }


def perform_self_propagation_ztests(vit_data: Dict, deb_data: Dict) -> List[Dict]:
    """
    Perform z-tests on self-propagation rates for each type (S4, S5, S6).

    Tests whether self-propagation rates differ significantly between ViT and DeBERTa
    for Advances, Transfers, and Benchmarks.
    """
    logger.info("\n" + "="*80)
    logger.info("TESTS S4/S5/S6: Two-Proportion z-tests on Self-Propagation Rates")
    logger.info("="*80)

    results = []

    # Compute totals for each type
    vit_totals = compute_type_totals(vit_data["transition_counts"])
    deb_totals = compute_type_totals(deb_data["transition_counts"])

    # Test each of the three main types
    test_types = ["ADVANCES", "TRANSFERS", "BENCHMARKS"]
    test_labels = {
        "ADVANCES": "S4",
        "TRANSFERS": "S5",
        "BENCHMARKS": "S6"
    }

    for rel_type in test_types:
        logger.info(f"\n{'-'*80}")
        logger.info(f"TEST {test_labels[rel_type]}: Self-propagation of {rel_type}")
        logger.info(f"{'-'*80}")

        # Get self-propagation counts (diagonal of transition matrix)
        vit_self = vit_data["transition_counts"].get(rel_type, {}).get(rel_type, 0)
        vit_total = vit_totals.get(rel_type, 0)

        deb_self = deb_data["transition_counts"].get(rel_type, {}).get(rel_type, 0)
        deb_total = deb_totals.get(rel_type, 0)

        if vit_total == 0 or deb_total == 0:
            logger.warning(f"  Skipping {rel_type} — insufficient data")
            continue

        # Calculate rates
        vit_rate = vit_self / vit_total * 100
        deb_rate = deb_self / deb_total * 100
        diff = vit_rate - deb_rate

        # Perform two-proportion z-test
        counts = [vit_self, deb_self]
        nobs = [vit_total, deb_total]
        z_stat, p_value = proportions_ztest(counts, nobs)

        logger.info(f"\nViT:     {vit_self:,}/{vit_total:,} = {vit_rate:.1f}%")
        logger.info(f"DeBERTa: {deb_self:,}/{deb_total:,} = {deb_rate:.1f}%")
        logger.info(f"Difference: {diff:+.1f} percentage points")
        logger.info(f"\nz-statistic: {z_stat:.3f}")
        logger.info(f"p-value:     {p_value:.4f}")

        if p_value < 0.05:
            logger.info("✓ SIGNIFICANT (p < 0.05)")
        else:
            logger.info("✗ NOT SIGNIFICANT (p ≥ 0.05)")

        results.append({
            "test": "z-test",
            "metric": f"self_propagation_{rel_type}",
            "type": rel_type,
            "vit_rate": vit_rate,
            "vit_count": vit_self,
            "vit_total": vit_total,
            "deb_rate": deb_rate,
            "deb_count": deb_self,
            "deb_total": deb_total,
            "difference_pp": diff,
            "z_statistic": z_stat,
            "p_value": p_value,
            "significant": p_value < 0.05
        })

    return results


def print_summary_table(coherence_result: Dict, self_prop_results: List[Dict]):
    """Print a publication-ready summary table of all test results."""
    logger.info("\n" + "="*80)
    logger.info("SUMMARY: All Seven Statistical Tests (S2-S7)")
    logger.info("="*80)

    print("\n" + "─"*100)
    print(f"{'Test':<8} {'Metric':<30} {'ViT %':<10} {'DeBERTa %':<12} {'Diff (pp)':<12} {'Stat':<10} {'p-value':<10} {'Sig':<5}")
    print("─"*100)

    # Coherence test (S2/S3/S7)
    r = coherence_result
    sig = "✓" if r['significant'] else "✗"
    t_str = f"t={r['t_statistic']:.2f}"
    print(f"{'S2/S3/S7':<8} {'Overall Coherence':<30} {r['vit_rate']:<10.1f} {r['deb_rate']:<12.1f} "
          f"{r['difference_pp']:<12.1f} {t_str:<10} {r['p_value']:<10.4f} {sig:<5}")

    # Self-propagation tests (S4, S5, S6)
    test_order = {"ADVANCES": "S4", "TRANSFERS": "S5", "BENCHMARKS": "S6"}
    for result in self_prop_results:
        rel_type = result['type']
        test_id = test_order[rel_type]
        sig = "✓" if result['significant'] else "✗"
        metric_name = f"{rel_type.capitalize()} Self-Prop"
        z_str = f"z={result['z_statistic']:.2f}"
        print(f"{test_id:<8} {metric_name:<30} {result['vit_rate']:<10.1f} {result['deb_rate']:<12.1f} "
              f"{result['difference_pp']:<12.1f} {z_str:<10} "
              f"{result['p_value']:<10.4f} {sig:<5}")

    print("─"*100)
    print("\nLegend:")
    print("  ✓ = Statistically significant (p < 0.05)")
    print("  ✗ = Not statistically significant (p ≥ 0.05)")
    print("  pp = percentage points")
    print()


def save_results_json(coherence_result: Dict, self_prop_results: List[Dict],
                     vit_data: Dict, deb_data: Dict, vit_backward: Dict, deb_backward: Dict,
                     output_path: str):
    """Save all test results to JSON file."""

    # Convert numpy types and bools to native Python types for JSON serialization
    def convert_to_json_serializable(obj):
        """Recursively convert numpy types and bools to JSON-serializable types."""
        if isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_json_serializable(item) for item in obj]
        elif isinstance(obj, (bool, type(True), type(False))):
            return bool(obj)
        elif hasattr(obj, 'item'):  # numpy types
            return obj.item()
        elif isinstance(obj, (int, float, str, type(None))):
            return obj
        else:
            return str(obj)

    output = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "description": "Statistical tests for coherence and self-propagation (S2-S7) plus backward statistics",
            "vit_total_paths": int(vit_data["total_paths"]),
            "deberta_total_paths": int(deb_data["total_paths"])
        },
        "coherence_test": convert_to_json_serializable(coherence_result),
        "self_propagation_tests": convert_to_json_serializable(self_prop_results),
        "backward_statistics": {
            "vit": convert_to_json_serializable(vit_backward),
            "deberta": convert_to_json_serializable(deb_backward)
        },
        "raw_data": {
            "vit": convert_to_json_serializable(vit_data),
            "deberta": convert_to_json_serializable(deb_data)
        }
    }

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    logger.info(f"Results saved to: {output_path}")


def print_backward_stats(vit_backward: Dict, deb_backward: Dict):
    """Print backward relationship statistics in a table."""
    logger.info("\n" + "="*80)
    logger.info("BACKWARD RELATIONSHIP STATISTICS")
    logger.info("="*80)

    print("\n" + "─"*100)
    print(f"{'Metric':<35} {'ViT':<25} {'DeBERTa':<25}")
    print("─"*100)

    # L-1 → L0 statistics
    vit_L1_total = vit_backward["L_minus_1_to_L0_total"]
    deb_L1_total = deb_backward["L_minus_1_to_L0_total"]

    for rel_type in BACKWARD_TYPES:
        vit_count = vit_backward["L_minus_1_to_L0"][rel_type]
        vit_pct = vit_backward["L_minus_1_to_L0_pct"][rel_type]
        deb_count = deb_backward["L_minus_1_to_L0"][rel_type]
        deb_pct = deb_backward["L_minus_1_to_L0_pct"][rel_type]

        vit_str = f"{vit_count}/{vit_L1_total} = {vit_pct:.1f}%"
        deb_str = f"{deb_count}/{deb_L1_total} = {deb_pct:.1f}%"

        print(f"{'L−1→L0: ' + rel_type + ' %':<35} {vit_str:<25} {deb_str:<25}")

    # L-2 → L-1 statistics
    vit_L2_total = vit_backward["L_minus_2_to_L_minus_1_total"]
    deb_L2_total = deb_backward["L_minus_2_to_L_minus_1_total"]

    for rel_type in BACKWARD_TYPES:
        vit_count = vit_backward["L_minus_2_to_L_minus_1"][rel_type]
        vit_pct = vit_backward["L_minus_2_to_L_minus_1_pct"][rel_type]
        deb_count = deb_backward["L_minus_2_to_L_minus_1"][rel_type]
        deb_pct = deb_backward["L_minus_2_to_L_minus_1_pct"][rel_type]

        vit_str = f"{vit_count}/{vit_L2_total} = {vit_pct:.1f}%"
        deb_str = f"{deb_count}/{deb_L2_total} = {deb_pct:.1f}%"

        print(f"{'L−2→L−1: ' + rel_type + ' %':<35} {vit_str:<25} {deb_str:<25}")

    print("─"*100)

    # Dominant types
    vit_dom_L1 = vit_backward['dominant_L_minus_1_to_L0'] or 'N/A'
    deb_dom_L1 = deb_backward['dominant_L_minus_1_to_L0'] or 'N/A'
    vit_dom_L2 = vit_backward['dominant_L_minus_2_to_L_minus_1'] or 'N/A'
    deb_dom_L2 = deb_backward['dominant_L_minus_2_to_L_minus_1'] or 'N/A'

    print(f"{'Dominant backward type':<35} {'':<25} {'':<25}")
    print(f"{'  L−1→L0':<35} {vit_dom_L1:<25} {deb_dom_L1:<25}")
    print(f"{'  L−2→L−1':<35} {vit_dom_L2:<25} {deb_dom_L2:<25}")


def main():
    """Run all statistical tests."""
    logger.info("="*80)
    logger.info("Statistical Tests for Coherence and Self-Propagation")
    logger.info("Testing ViT vs DeBERTa citation propagation patterns")
    logger.info("="*80)

    # Extract transition data from both databases
    vit_data = extract_transition_data("vit")
    deb_data = extract_transition_data("deberta")

    # Extract backward statistics
    vit_backward = extract_backward_stats("vit")
    deb_backward = extract_backward_stats("deberta")

    # Perform tests
    coherence_result = perform_coherence_ttest(vit_data, deb_data)
    self_prop_results = perform_self_propagation_ztests(vit_data, deb_data)

    # Print summary
    print_summary_table(coherence_result, self_prop_results)
    print_backward_stats(vit_backward, deb_backward)

    # Save results
    output_path = "data/statistical_tests_results.json"
    save_results_json(coherence_result, self_prop_results, vit_data, deb_data,
                     vit_backward, deb_backward, output_path)

    logger.success("\n✅ All statistical tests completed!")


if __name__ == "__main__":
    main()



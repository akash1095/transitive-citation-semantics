"""
Model Comparison and Analysis

Compares Qwen3 vs Claude classifications and computes comprehensive metrics:
- Cohen's kappa per relationship type
- Precision, Recall, F1 per type
- Macro-averaged F1
- Confusion matrices
- Agreement statistics
"""

import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import defaultdict, Counter
from datetime import datetime
from loguru import logger

from citation_semantics.evaluation.comparison_metrics import ComparisonMetrics


# Relationship types
BACKWARD_TYPES = ["Builds-Upon", "Originates", "Investigates"]
FORWARD_TYPES = ["Advances", "Transfers", "Benchmarks", "Investigates"]
ALL_TYPES = list(set(BACKWARD_TYPES + FORWARD_TYPES))


class ModelComparator:
    """Compare two classification models (Qwen3 vs Claude)."""

    def __init__(self):
        """Initialize model comparator."""
        self.metrics_calculator = ComparisonMetrics()
        logger.info("Model comparator initialized")

    def normalize_relationship_type(self, rel_type: str) -> str:
        """
        Normalize relationship type to standard format.

        Converts between Neo4j format (INVESTIGATES) and LLM format (Investigates)
        to a canonical format for comparison.

        Args:
            rel_type: Relationship type in any format

        Returns:
            Normalized type (title case with hyphens): "Investigates", "Builds-Upon", etc.
        """
        if not rel_type or rel_type == "NONE":
            return "NONE"

        # Convert from Neo4j format (INVESTIGATES, BUILDS_UPON) to standard format
        # INVESTIGATES -> Investigates
        # BUILDS_UPON -> Builds-Upon
        if rel_type.isupper() and "_" in rel_type:
            # Neo4j format: BUILDS_UPON -> Builds-Upon
            parts = rel_type.split("_")
            return "-".join(word.capitalize() for word in parts)
        elif rel_type.isupper():
            # Neo4j format without underscore: INVESTIGATES -> Investigates
            return rel_type.capitalize()
        else:
            # Already in standard format (Investigates, Builds-Upon)
            return rel_type

    def extract_primary_type(self, relationship_types: List[str]) -> str:
        """
        Extract primary relationship type from list.

        Args:
            relationship_types: List of relationship types

        Returns:
            Primary type (first in list) or "NONE" if empty
        """
        if not relationship_types or len(relationship_types) == 0:
            return "NONE"
        return relationship_types[0]

    def prepare_comparison_data(
        self, results: List[Dict[str, Any]]
    ) -> Dict[str, List[str]]:
        """
        Prepare data for comparison from results.

        Normalizes both Qwen3 and Claude labels to the same format for fair comparison.

        Args:
            results: List of edges with both Qwen3 and Claude classifications

        Returns:
            Dictionary with qwen3_labels and claude_labels lists (both normalized)
        """
        qwen3_labels = []
        claude_labels = []

        for edge in results:
            # Extract Qwen3 prediction (from relationship_type field in Neo4j format)
            qwen3_type = edge.get("relationship_type", "NONE")
            if qwen3_type == "NONE" or not qwen3_type:
                qwen3_type = "NONE"
            else:
                # Normalize from Neo4j format (INVESTIGATES) to standard format (Investigates)
                qwen3_type = self.normalize_relationship_type(qwen3_type)

            # Extract Claude prediction (already in standard format)
            claude_classification = edge.get("claude_classification")
            if claude_classification and claude_classification.get("relationship_types"):
                claude_type = self.extract_primary_type(
                    claude_classification["relationship_types"]
                )
                # Normalize just in case
                claude_type = self.normalize_relationship_type(claude_type)
            else:
                claude_type = "NONE"

            qwen3_labels.append(qwen3_type)
            claude_labels.append(claude_type)

            # Log first few for debugging
            if len(qwen3_labels) <= 3:
                logger.debug(f"Edge {len(qwen3_labels)}: Qwen3={qwen3_type}, Claude={claude_type}")

        return {
            "qwen3_labels": qwen3_labels,
            "claude_labels": claude_labels,
        }

    def compute_all_metrics(
        self,
        qwen3_labels: List[str],
        claude_labels: List[str],
        relationship_types: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Compute all comparison metrics.

        Args:
            qwen3_labels: Qwen3 predictions
            claude_labels: Claude predictions
            relationship_types: List of types to evaluate (default: all 6 types)

        Returns:
            Dictionary with all metrics
        """
        if relationship_types is None:
            relationship_types = ALL_TYPES

        logger.info("Computing comparison metrics...")

        # Overall Cohen's kappa
        overall_kappa = self.metrics_calculator.cohens_kappa(qwen3_labels, claude_labels)

        # Per-type metrics (using Claude as ground truth)
        per_type_metrics = self.metrics_calculator.calculate_per_type_metrics(
            y_true=claude_labels,  # Claude as reference
            y_pred=qwen3_labels,   # Qwen3 as prediction
            relationship_types=relationship_types,
        )

        # Per-type Cohen's kappa
        per_type_kappa = {}
        for rel_type in relationship_types:
            # Binary labels: this type vs others
            qwen3_binary = ["POS" if label == rel_type else "NEG" for label in qwen3_labels]
            claude_binary = ["POS" if label == rel_type else "NEG" for label in claude_labels]
            kappa = self.metrics_calculator.cohens_kappa(claude_binary, qwen3_binary)
            per_type_kappa[rel_type] = kappa

        # Macro-averaged metrics
        macro_metrics = self.metrics_calculator.calculate_macro_metrics(per_type_metrics)

        # Confusion matrix
        confusion_matrix, labels = self.metrics_calculator.calculate_confusion_matrix(
            y_true=claude_labels,
            y_pred=qwen3_labels,
        )

        # Agreement statistics
        agreement_stats = self.metrics_calculator.calculate_agreement_stats(
            y_true=claude_labels,
            y_pred=qwen3_labels,
        )

        logger.success("Metrics computation complete")

        return {
            "overall_kappa": overall_kappa,
            "per_type_kappa": per_type_kappa,
            "per_type_metrics": per_type_metrics,
            "macro_metrics": macro_metrics,
            "confusion_matrix": confusion_matrix,
            "confusion_matrix_labels": labels,
            "agreement_stats": agreement_stats,
        }

    def save_metrics_report(
        self,
        metrics: Dict[str, Any],
        output_dir: str = "./data/comparison_results",
        prefix: str = "comparison",
    ) -> Dict[str, str]:
        """
        Save metrics to JSON and CSV files.

        Args:
            metrics: Computed metrics dictionary
            output_dir: Output directory
            prefix: File prefix

        Returns:
            Dictionary with file paths
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save full metrics as JSON
        json_file = Path(output_dir) / f"{prefix}_metrics_{timestamp}.json"
        with open(json_file, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Saved metrics JSON to: {json_file}")

        # Save per-type metrics as CSV
        csv_file = Path(output_dir) / f"{prefix}_per_type_{timestamp}.csv"
        self._save_per_type_csv(metrics["per_type_metrics"], metrics["per_type_kappa"], csv_file)

        # Save summary as CSV
        summary_file = Path(output_dir) / f"{prefix}_summary_{timestamp}.csv"
        self._save_summary_csv(metrics, summary_file)

        return {
            "json": str(json_file),
            "per_type_csv": str(csv_file),
            "summary_csv": str(summary_file),
        }

    def _save_per_type_csv(
        self,
        per_type_metrics: Dict[str, Dict[str, float]],
        per_type_kappa: Dict[str, float],
        csv_file: Path,
    ):
        """Save per-type metrics to CSV."""
        rows = []
        for rel_type, metrics in per_type_metrics.items():
            row = {
                "relationship_type": rel_type,
                "cohens_kappa": round(per_type_kappa.get(rel_type, 0.0), 4),
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "f1": round(metrics["f1"], 4),
                "support": metrics["support"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
            }
            rows.append(row)

        # Sort by F1 descending
        rows.sort(key=lambda x: x["f1"], reverse=True)

        with open(csv_file, "w", newline="") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

        logger.info(f"Saved per-type metrics CSV to: {csv_file}")

    def _save_summary_csv(self, metrics: Dict[str, Any], csv_file: Path):
        """Save summary metrics to CSV."""
        rows = [
            {
                "metric": "Overall Cohen's Kappa",
                "value": round(metrics["overall_kappa"], 4),
            },
            {
                "metric": "Macro-averaged Precision",
                "value": round(metrics["macro_metrics"]["macro_precision"], 4),
            },
            {
                "metric": "Macro-averaged Recall",
                "value": round(metrics["macro_metrics"]["macro_recall"], 4),
            },
            {
                "metric": "Macro-averaged F1",
                "value": round(metrics["macro_metrics"]["macro_f1"], 4),
            },
            {
                "metric": "Agreement Rate",
                "value": round(metrics["agreement_stats"]["agreement_rate"], 4),
            },
            {
                "metric": "Total Samples",
                "value": metrics["agreement_stats"]["total_samples"],
            },
        ]

        with open(csv_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "value"])
            writer.writeheader()
            writer.writerows(rows)

        logger.info(f"Saved summary CSV to: {csv_file}")

    def print_metrics_report(self, metrics: Dict[str, Any]):
        """
        Print formatted metrics report to console.

        Args:
            metrics: Computed metrics dictionary
        """
        print("\n" + "=" * 80)
        print("QWEN3 vs CLAUDE COMPARISON REPORT")
        print("=" * 80)

        # Overall metrics
        print("\n📊 OVERALL METRICS")
        print("-" * 80)
        print(f"Overall Cohen's Kappa:      {metrics['overall_kappa']:.4f}")
        print(f"Macro-averaged Precision:   {metrics['macro_metrics']['macro_precision']:.4f}")
        print(f"Macro-averaged Recall:      {metrics['macro_metrics']['macro_recall']:.4f}")
        print(f"Macro-averaged F1:          {metrics['macro_metrics']['macro_f1']:.4f}")
        print(f"Agreement Rate:             {metrics['agreement_stats']['agreement_rate']:.4f}")
        print(f"Total Samples:              {metrics['agreement_stats']['total_samples']}")

        # Per-type metrics
        print("\n📈 PER-TYPE METRICS")
        print("-" * 80)
        print(f"{'Type':<20} {'Kappa':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Support':>10}")
        print("-" * 80)

        for rel_type in sorted(metrics["per_type_metrics"].keys()):
            m = metrics["per_type_metrics"][rel_type]
            kappa = metrics["per_type_kappa"].get(rel_type, 0.0)
            print(
                f"{rel_type:<20} {kappa:>8.4f} {m['precision']:>8.4f} "
                f"{m['recall']:>8.4f} {m['f1']:>8.4f} {m['support']:>10}"
            )

        print("=" * 80 + "\n")


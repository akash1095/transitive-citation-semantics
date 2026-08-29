"""
Run Ablation Study for Citation Semantic Classification

This script runs three classification experiments to compare:
1. Abstract-only: Classification using only paper abstracts
2. Context-only: Classification using only citation contexts  
3. Hybrid: Classification using both (the proposed approach)

Usage:
    python run_ablation_study.py --condition [abstract-only|context-only|hybrid]
    
Or run all conditions:
    python run_ablation_study.py --all
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# Modified prompts for ablation conditions
ABSTRACT_ONLY_PROMPT = """Analyze the semantic relationship between these two papers based on their ABSTRACTS ONLY.

CITING PAPER (newer):
Title: {citing_title}
Abstract: {citing_abstract}

CITED PAPER (older/referenced):
Title: {cited_title}
Abstract: {cited_abstract}

Based ONLY on the abstracts above, classify the relationship type from CITING to CITED paper.
Select from: {relationship_types}

Respond in JSON format with your classification and reasoning."""

CONTEXT_ONLY_PROMPT = """Analyze the semantic relationship based on CITATION CONTEXT ONLY.

CITING PAPER: {citing_title}
CITED PAPER: {cited_title}

CITATION CONTEXT (how CITING paper mentions CITED paper):
{citation_context}

Based ONLY on the citation context above, classify the relationship type.
Select from: {relationship_types}

Respond in JSON format with your classification and reasoning."""


def create_ablation_classifier(condition: str):
    """
    Create a modified classifier for the specified ablation condition.
    
    Args:
        condition: One of 'abstract-only', 'context-only', or 'hybrid'
    
    Returns:
        Classifier instance with modified prompts
    """
    from citation_semantics.evaluation.claude_classifier import ClaudeClassifier
    from citation_semantics.evaluation.anthropic_client import AnthropicClient
    
    anthropic_client = AnthropicClient(api_key=os.getenv("ANTHROPIC_API_KEY"))
    classifier = ClaudeClassifier(anthropic_client)
    
    if condition == "abstract-only":
        # Override the create_classification_prompt method to exclude contexts
        def create_prompt_abstract_only(self, citing_title, citing_abstract, cited_title, 
                                        cited_abstract, citing_layer, cited_layer, citation_contexts=None):
            relationship_types = "Builds-Upon, Originates, Advances, Transfers, Benchmarks, Investigates"
            return ABSTRACT_ONLY_PROMPT.format(
                citing_title=citing_title,
                citing_abstract=citing_abstract,
                cited_title=cited_title,
                cited_abstract=cited_abstract,
                relationship_types=relationship_types
            )
        
        classifier.create_classification_prompt = create_prompt_abstract_only.__get__(classifier)
        
    elif condition == "context-only":
        # Override to use only citation contexts
        def create_prompt_context_only(self, citing_title, citing_abstract, cited_title,
                                       cited_abstract, citing_layer, cited_layer, citation_contexts=None):
            relationship_types = "Builds-Upon, Originates, Advances, Transfers, Benchmarks, Investigates"
            context_text = "\n".join(f"- {ctx}" for ctx in citation_contexts if ctx) if citation_contexts else "Not available"
            
            return CONTEXT_ONLY_PROMPT.format(
                citing_title=citing_title,
                cited_title=cited_title,
                citation_context=context_text,
                relationship_types=relationship_types
            )
        
        classifier.create_classification_prompt = create_prompt_context_only.__get__(classifier)
    
    # 'hybrid' uses the default classifier with both abstracts and contexts
    
    return classifier


def run_ablation_experiment(condition: str, sample_file: str, output_dir: str):
    """
    Run classification experiment for a specific ablation condition.
    
    Args:
        condition: 'abstract-only', 'context-only', or 'hybrid'
        sample_file: Path to sampled edges JSON file
        output_dir: Output directory for results
    """
    logger.info(f"\n{'='*80}")
    logger.info(f"RUNNING ABLATION STUDY: {condition.upper()} CONDITION")
    logger.info(f"{'='*80}")
    
    # Load sample edges
    with open(sample_file, 'r') as f:
        edges = json.load(f)
    
    logger.info(f"Loaded {len(edges)} sampled edges")
    
    # Filter edges with citation context (for context-only and hybrid)
    if condition == "context-only":
        edges_with_context = [e for e in edges if e.get("citation_contexts")]
        logger.info(f"Using {len(edges_with_context)} edges with citation contexts")
        edges = edges_with_context
    
    # Create classifier for this condition
    classifier = create_ablation_classifier(condition)
    
    # Submit batch
    logger.info(f"\nSubmitting batch for {condition} condition...")
    batch_id = classifier.submit_batch_classification(
        edges=edges,
        output_dir=output_dir,
    )
    
    logger.success(f"✅ Batch submitted: {batch_id}")
    logger.info(f"\nTo collect results later, run:")
    logger.info(f"  python -c \"from run_ablation_study import collect_ablation_results; "
                f"collect_ablation_results('{batch_id}', '{condition}', '{output_dir}')\"")
    
    return batch_id


def collect_ablation_results(batch_id: str, condition: str, output_dir: str):
    """Collect results for an ablation batch."""
    from citation_semantics.evaluation.claude_classifier import ClaudeClassifier
    from citation_semantics.evaluation.anthropic_client import AnthropicClient
    
    logger.info(f"Collecting results for {condition} - batch {batch_id}")
    
    anthropic_client = AnthropicClient(api_key=os.getenv("ANTHROPIC_API_KEY"))
    classifier = ClaudeClassifier(anthropic_client)
    
    # Load sample edges
    sample_file = Path(output_dir) / "stratified_sample.json"
    with open(sample_file, 'r') as f:
        edges = json.load(f)
    
    # Collect results
    results = classifier.collect_batch_results(
        batch_id=batch_id,
        edges=edges,
        output_dir=output_dir,
    )
    
    # Save to ablation-specific file
    output_file = Path(output_dir) / f"ablation_{condition}.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.success(f"✅ Results saved to {output_file}")

    return results


def main():
    """Main entry point for ablation study experiments."""
    parser = argparse.ArgumentParser(
        description="Run ablation study experiments for semantic citation classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run abstract-only condition
  python run_ablation_study.py --condition abstract-only

  # Run all three conditions
  python run_ablation_study.py --all

  # Collect results for a specific batch
  python run_ablation_study.py --collect BATCH_ID --condition abstract-only
        """
    )

    # Action selection
    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        "--condition",
        choices=["abstract-only", "context-only", "hybrid"],
        help="Run experiment for specific condition"
    )
    action_group.add_argument(
        "--all",
        action="store_true",
        help="Run all three conditions sequentially"
    )
    action_group.add_argument(
        "--collect",
        metavar="BATCH_ID",
        help="Collect results for a batch"
    )

    # Additional options
    parser.add_argument(
        "--sample-file",
        default="./data/comparison_results/stratified_sample.json",
        help="Path to sampled edges file (default: comparison_results/stratified_sample.json)"
    )
    parser.add_argument(
        "--output-dir",
        default="./data/comparison_results",
        help="Output directory (default: ./data/comparison_results)"
    )

    args = parser.parse_args()

    # Execute action
    if args.collect:
        # Collect results
        if not args.condition:
            parser.error("--collect requires --condition")
        collect_ablation_results(args.collect, args.condition, args.output_dir)

    elif args.all:
        # Run all conditions
        print("\n" + "="*80)
        print("RUNNING COMPLETE ABLATION STUDY (3 CONDITIONS)")
        print("="*80)

        conditions = ["abstract-only", "context-only", "hybrid"]
        batch_ids = {}

        for condition in conditions:
            batch_id = run_ablation_experiment(condition, args.sample_file, args.output_dir)
            batch_ids[condition] = batch_id

        print("\n" + "="*80)
        print("✅ ALL ABLATION EXPERIMENTS SUBMITTED!")
        print("="*80)
        print("\nBatch IDs:")
        for condition, batch_id in batch_ids.items():
            print(f"  {condition}: {batch_id}")

        print("\nTo collect results after batches complete, run:")
        for condition, batch_id in batch_ids.items():
            print(f"  python run_ablation_study.py --collect {batch_id} --condition {condition}")

    else:
        # Run single condition
        run_ablation_experiment(args.condition, args.sample_file, args.output_dir)


if __name__ == "__main__":
    main()

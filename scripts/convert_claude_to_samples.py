#!/usr/bin/env python3
"""
Convert Claude Annotation Results to evaluate_prompts.py Format

Converts Claude batch annotation results into the format expected by evaluate_prompts.py
so you can use Claude's annotations as ground truth for testing your prompts.

Usage:
    python scripts/convert_claude_to_samples.py \
        --input data/annotation_batches/annotation_results_msgbatch_xxx.json \
        --output data/claude_annotated_samples.json
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Any


def determine_direction(citing_layer: int, cited_layer: int) -> str:
    """
    Determine citation direction based on layers.

    Layer semantics:
      L0 = seed paper
      L-1, L-2 = papers cited BY seed (backward layers)
      L+1, L+2 = papers that CITE seed (forward layers)

    Backward relationships (L-2→L-1, L-1→L0):
      - Cited paper is in negative layer (L-1, L-2)
      - Example: Transformer (L0) cites Attention (L-1) → Builds-Upon

    Forward relationships (L0→L+1, L+1→L+2):
      - Cited paper is L0 or positive, AND citing paper is in higher positive layer
      - Example: BERT (L+1) cites Transformer (L0) → Advances
    """
    if citing_layer is None or cited_layer is None:
        return "unknown"

    # Backward: cited paper is in negative layer (older foundational work)
    if cited_layer < 0:
        return "backward"

    # Forward: cited paper is seed or forward layer, citing paper is higher
    elif cited_layer >= 0 and citing_layer > cited_layer:
        return "forward"

    # Same layer or other cases
    else:
        return "same_layer"


def format_layer_transition(citing_layer: int, cited_layer: int) -> str:
    """Format layer transition string."""
    if citing_layer is None or cited_layer is None:
        return "unknown"
    return f"L{cited_layer}→L{citing_layer}"


def convert_annotation_to_sample(
    annotation_result: Dict[str, Any], sample_index: int
) -> Dict[str, Any]:
    """
    Convert a single Claude annotation result to evaluate_prompts.py format.

    Args:
        annotation_result: Single result from Claude annotation batch
        sample_index: Index for generating sample ID

    Returns:
        Sample dictionary in evaluate_prompts.py format
    """
    # Extract Claude's annotations
    claude_annot = annotation_result.get("claude_annotation", {})
    relationships = claude_annot.get("relationships", [])

    # Extract relationship types (Claude's ground truth)
    expected_relationships = [rel["type"] for rel in relationships]

    # Determine direction
    citing_layer = annotation_result.get("citing_layer")
    cited_layer = annotation_result.get("cited_layer")
    direction = determine_direction(citing_layer, cited_layer)
    layer_transition = format_layer_transition(citing_layer, cited_layer)

    # Generate sample ID
    rel_types_str = (
        "_".join([r.lower().replace("-", "_") for r in expected_relationships])
        if expected_relationships
        else "no_relationship"
    )
    sample_id = f"{direction}_{sample_index}_{rel_types_str}"

    # Build sample in evaluate_prompts.py format
    sample = {
        "id": sample_id,
        "direction": direction,
        "layer_transition": layer_transition,
        "citing_paper": {
            "paper_id": annotation_result.get("citing_id"),
            "title": annotation_result.get("citing_title"),
            "abstract": annotation_result.get("citing_abstract"),
            "layer": citing_layer,
        },
        "cited_paper": {
            "paper_id": annotation_result.get("cited_id"),
            "title": annotation_result.get("cited_title"),
            "abstract": annotation_result.get("cited_abstract"),
            "layer": cited_layer,
        },
        "citation_context": annotation_result.get("citation_contexts", []),
        "citation_intent": annotation_result.get("citation_intents", []),
        "expected_relationships": expected_relationships,
        "notes": claude_annot.get("notes", ""),
        "claude_metadata": {
            "no_relationship_reason": claude_annot.get("no_relationship_reason", ""),
            "relationship_details": [
                {
                    "type": rel["type"],
                    "evidence": rel.get("evidence", ""),
                    "confidence": rel.get("confidence", ""),
                    "justification": rel.get("justification", ""),
                }
                for rel in relationships
            ],
        },
    }

    return sample


def convert_claude_annotations(
    input_file: str, output_file: str, max_samples: int = None
):
    """
    Convert Claude annotation results to evaluate_prompts.py format.

    Args:
        input_file: Path to Claude annotation results JSON
        output_file: Path to save converted samples
        max_samples: Maximum number of samples to convert (None = all)
    """
    print(f"Loading Claude annotations from: {input_file}")

    with open(input_file, "r") as f:
        data = json.load(f)

    results = data.get("results", [])
    print(f"Found {len(results)} annotation results")

    # Filter out errors
    valid_results = [
        r for r in results if r.get("claude_annotation") and not r.get("error")
    ]
    print(f"Valid annotations: {len(valid_results)}")

    if max_samples:
        valid_results = valid_results[:max_samples]
        print(f"Limiting to {max_samples} samples")

    # Separate by direction
    backward_samples = []
    forward_samples = []
    other_samples = []

    for idx, result in enumerate(valid_results):
        sample = convert_annotation_to_sample(result, idx)

        if sample["direction"] == "backward":
            backward_samples.append(sample)
        elif sample["direction"] == "forward":
            forward_samples.append(sample)
        else:
            other_samples.append(sample)

    # Build output structure
    output_data = {
        "description": "Samples annotated by Claude Sonnet 4.5 via Anthropic Batch API",
        "source": input_file,
        "total_samples": len(valid_results),
        "backward_examples": backward_samples,
        "forward_examples": forward_samples,
    }

    if other_samples:
        output_data["other_examples"] = other_samples

    # Save to file
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n{'='*60}")
    print(f"CONVERSION COMPLETE")
    print(f"{'='*60}")
    print(f"Output file: {output_file}")
    print(f"Total samples: {len(valid_results)}")
    print(f"  Backward: {len(backward_samples)}")
    print(f"  Forward: {len(forward_samples)}")
    if other_samples:
        print(f"  Other: {len(other_samples)}")
    print(f"\nYou can now run:")
    print(f"  python scripts/evaluate_prompts.py --samples {output_file}")
    print(f"{'='*60}\n")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Convert Claude annotation results to evaluate_prompts.py format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert Claude annotations
  python scripts/convert_claude_to_samples.py \\
      --input data/annotation_batches/annotation_results_msgbatch_xxx.json \\
      --output data/claude_annotated_samples.json

  # Limit to first 20 samples
  python scripts/convert_claude_to_samples.py \\
      --input data/annotation_batches/annotation_results_msgbatch_xxx.json \\
      --output data/claude_annotated_samples.json \\
      --max-samples 20
        """,
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to Claude annotation results JSON file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/claude_annotated_samples.json",
        help="Path to save converted samples (default: data/claude_annotated_samples.json)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="Maximum number of samples to convert (default: all)",
    )

    args = parser.parse_args()

    # Check input file exists
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    # Convert
    convert_claude_annotations(
        input_file=args.input, output_file=args.output, max_samples=args.max_samples
    )

    return 0


if __name__ == "__main__":
    exit(main())

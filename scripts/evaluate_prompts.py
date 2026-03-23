#!/usr/bin/env python3
"""
Prompt Evaluation Script

Test and refine relationship extraction prompts on sample abstracts
before running full extraction pipeline.

Usage:
    python scripts/evaluate_prompts.py
    python scripts/evaluate_prompts.py --samples data/my_samples.json
    python scripts/evaluate_prompts.py --model llama3.2 --verbose
"""

import json
import sys
import asyncio
from pathlib import Path
from typing import Dict, List, Any
import argparse

from loguru import logger

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from citation_semantics.relationship.openai_client import OpenAIClient, OpenAIConfig
from citation_semantics.relationship.schema import RelationshipAnalysis
from citation_semantics.relationship.prompts import format_prompt, SYSTEM_PROMPT


def load_samples(filepath: str) -> Dict[str, Any]:
    """Load sample abstracts from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


async def evaluate_sample_async(
    sample: Dict[str, Any], llm_client: OpenAIClient, verbose: bool = False
) -> Dict[str, Any]:
    """Evaluate a single sample asynchronously and return results.

    Args:
        sample: Sample dictionary with citing/cited papers
        llm_client: OpenAI-compatible LLM client instance
        verbose: Whether to print detailed output

    Returns:
        Evaluation result dictionary
    """
    sample_id = sample["id"]
    direction = sample["direction"]
    expected = sample["expected_relationships"]

    # Prepare papers
    citing_paper = {
        "title": sample["citing_paper"]["title"],
        "abstract": sample["citing_paper"]["abstract"],
    }
    cited_paper = {
        "title": sample["cited_paper"]["title"],
        "abstract": sample["cited_paper"]["abstract"],
    }

    # Get citation context if available
    citation_contexts = sample.get("citation_context", [])
    citation_intents = sample.get("citation_intent", [])

    # Format prompt
    prompt = format_prompt(
        citing_paper=citing_paper,
        cited_paper=cited_paper,
        direction=direction,
        citation_contexts=citation_contexts if citation_contexts else None,
    )

    if verbose:
        logger.info(f"\n{'='*80}")
        logger.info(f"Sample: {sample_id}")
        logger.info(f"Direction: {direction} ({sample['layer_transition']})")
        logger.info(f"Citing: {citing_paper['title'][:60]}...")
        logger.info(f"Cited: {cited_paper['title'][:60]}...")

    # Run inference asynchronously
    try:
        result = await llm_client.ainvoke(
            system_prompt=SYSTEM_PROMPT, user_prompt=prompt, schema=RelationshipAnalysis
        )

        if result is None:
            logger.error(f"Failed to extract relationships for {sample_id}")
            return {
                "sample_id": sample_id,
                "success": False,
                "error": "Extraction failed",
            }

        # Extract relationship types
        extracted_types = [r.type for r in result.relationships]

        # Compare with expected
        expected_set = set(expected)
        extracted_set = set(extracted_types)

        correct = expected_set == extracted_set
        missing = expected_set - extracted_set
        extra = extracted_set - expected_set

        # Calculate match type
        if correct:
            match_type = "✓ Correct"
        elif len(missing) == 0 and len(extra) > 0:
            match_type = "⊕ Extra"
        elif len(extra) == 0 and len(missing) > 0:
            match_type = "⊖ Missing"
        else:
            match_type = "✗ Incorrect"

        if verbose:
            logger.info(f"\nExpected: {expected}")
            logger.info(f"Extracted: {extracted_types}")
            logger.info(f"Match: {match_type}")

            if result.relationships:
                logger.info(f"\nDetails:")
                for rel in result.relationships:
                    logger.info(f"  - {rel.type} ({rel.confidence})")
                    logger.info(f"    Evidence: {rel.evidence}")
                    logger.info(f"    Explanation: {rel.explanation}")
            else:
                logger.info("\nNo relationships extracted")

        return {
            "sample_id": sample_id,
            "success": True,
            "expected": expected,
            "extracted": extracted_types,
            "correct": correct,
            "missing": list(missing),
            "extra": list(extra),
            "match_type": match_type,
            "details": [
                {
                    "type": r.type,
                    "confidence": r.confidence,
                    "evidence": r.evidence,
                    "explanation": r.explanation,
                }
                for r in result.relationships
            ],
        }

    except Exception as e:
        logger.error(f"Error evaluating {sample_id}: {e}")
        return {"sample_id": sample_id, "success": False, "error": str(e)}


def print_summary(results: List[Dict[str, Any]]):
    """Print summary statistics of evaluation results."""
    total = len(results)
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    if not successful:
        logger.error("No successful evaluations!")
        return

    correct = [r for r in successful if r["correct"]]
    incorrect = [r for r in successful if not r["correct"]]

    logger.info(f"\n{'='*80}")
    logger.info("SUMMARY")
    logger.info(f"{'='*80}")
    logger.info(f"Total samples: {total}")
    logger.info(f"Successful: {len(successful)} ({len(successful)/total*100:.1f}%)")
    logger.info(f"Failed: {len(failed)} ({len(failed)/total*100:.1f}%)")
    logger.info(f"\nCorrect: {len(correct)} ({len(correct)/len(successful)*100:.1f}%)")
    logger.info(
        f"Incorrect: {len(incorrect)} ({len(incorrect)/len(successful)*100:.1f}%)"
    )

    # Count by relationship type
    type_stats = {}
    for result in successful:
        for expected_type in result["expected"]:
            if expected_type not in type_stats:
                type_stats[expected_type] = {"total": 0, "correct": 0}
            type_stats[expected_type]["total"] += 1
            if expected_type in result["extracted"]:
                type_stats[expected_type]["correct"] += 1

    if type_stats:
        logger.info(f"\nBy Relationship Type:")
        for rel_type, stats in sorted(type_stats.items()):
            correct_count = stats["correct"]
            total_count = stats["total"]
            pct = correct_count / total_count * 100 if total_count > 0 else 0
            status = "✓" if pct == 100 else "⚠" if pct >= 50 else "✗"
            logger.info(
                f"  {status} {rel_type}: {correct_count}/{total_count} ({pct:.1f}%)"
            )

    # Show incorrect cases
    if incorrect:
        logger.info(f"\nIncorrect Cases:")
        for result in incorrect:
            logger.info(f"  - {result['sample_id']}")
            logger.info(f"    Expected: {result['expected']}")
            logger.info(f"    Extracted: {result['extracted']}")
            if result["missing"]:
                logger.info(f"    Missing: {result['missing']}")
            if result["extra"]:
                logger.info(f"    Extra: {result['extra']}")


async def evaluate_batch_async(
    samples: List[Dict[str, Any]],
    llm_client: OpenAIClient,
    concurrency: int = 4,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """
    Evaluate samples in batches with controlled concurrency.

    Args:
        samples: List of samples to evaluate
        llm_client: OpenAI-compatible LLM client instance
        concurrency: Maximum number of concurrent requests
        verbose: Whether to print detailed output

    Returns:
        List of evaluation results
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def evaluate_with_semaphore(
        sample: Dict[str, Any], index: int
    ) -> Dict[str, Any]:
        async with semaphore:
            logger.info(f"Evaluating {index}/{len(samples)}: {sample['id']}")
            return await evaluate_sample_async(sample, llm_client, verbose)

    # Create tasks for all samples
    tasks = [evaluate_with_semaphore(sample, i) for i, sample in enumerate(samples, 1)]

    # Run all tasks concurrently (but limited by semaphore)
    results = await asyncio.gather(*tasks)

    return results


async def main_async(args):
    """Async main evaluation function."""
    # Configure logger
    logger.remove()
    logger.add(sys.stderr, level="INFO" if args.verbose else "WARNING")
    logger.add(
        sys.stderr, level="INFO", filter=lambda record: "SUMMARY" in record["message"]
    )

    logger.info(f"Loading samples from {args.samples}...")
    samples_data = load_samples(args.samples)

    # Collect samples based on direction filter
    all_samples = []
    if args.direction in ["backward", "all"]:
        all_samples.extend(samples_data.get("backward_examples", []))
    if args.direction in ["forward", "all"]:
        all_samples.extend(samples_data.get("forward_examples", []))

    if not all_samples:
        logger.error("No samples found!")
        return

    logger.info(f"Found {len(all_samples)} samples to evaluate")

    # Initialize OpenAI-compatible LLM client
    logger.info(
        f"Initializing OpenAI-compatible LLM client: {args.model} @ {args.base_url}"
    )
    openai_config = OpenAIConfig(
        base_url="http://194.228.55.129:33397/v1/",
        api_key="5a3fed74a5f0a8d9812066aedb904329b97f68e80a0c974082f5f54c91b857ed",
        model=args.model,
        temperature=0.1,
        max_tokens=2048,
        timeout=120,
        max_retries=3,
        enable_thinking=True,
    )
    llm_client = OpenAIClient(config=openai_config)

    # Evaluate samples with concurrency
    logger.info(f"Evaluating with concurrency={args.concurrency}")
    results = await evaluate_batch_async(
        samples=all_samples,
        llm_client=llm_client,
        concurrency=args.concurrency,
        verbose=args.verbose,
    )

    # Print summary
    print_summary(results)

    # Save results
    output_file = Path(args.samples).parent / "evaluation_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to {output_file}")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(
        description="Evaluate relationship extraction prompts"
    )
    parser.add_argument(
        "--samples",
        type=str,
        default="data/sample_abstracts.json",
        help="Path to sample abstracts JSON file",
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-8B", help="Ollama model name"
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://194.228.55.129:37311",
        help="Ollama base URL",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print detailed output for each sample"
    )
    parser.add_argument(
        "--direction",
        type=str,
        choices=["backward", "forward", "all"],
        default="all",
        help="Evaluate only backward, forward, or all samples",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Number of concurrent requests (default: 4)",
    )

    args = parser.parse_args()

    # Run async main
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

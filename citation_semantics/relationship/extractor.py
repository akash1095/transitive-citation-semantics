import asyncio
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
from tqdm import tqdm

from citation_semantics.relationship.openai_client import OpenAIClient
from citation_semantics.relationship.schema import (
    RelationshipAnalysis,
    determine_direction,
)
from citation_semantics.relationship.prompts import format_prompt, SYSTEM_PROMPT
from citation_semantics.knowledge_graph.neo4j_client import Neo4jClient


class RelationshipExtractor:
    """Layer-aware relationship extractor with resumable batch processing."""

    def __init__(
        self,
        llm_client: OpenAIClient,
        neo4j_client: Neo4jClient,
        batch_size: int = 20,
        max_concurrent: int = 16,
    ):
        """
        Initialize relationship extractor.

        Args:
            llm_client: OpenAI-compatible LLM client for inference
            neo4j_client: Neo4j client for database operations
            batch_size: Number of pairs to process before saving
            max_concurrent: Maximum concurrent LLM requests
        """
        self.llm_client = llm_client
        self.neo4j_client = neo4j_client
        self.batch_size = batch_size
        self.max_concurrent = max_concurrent

        logger.info(
            f"Relationship extractor initialized: "
            f"batch_size={batch_size}, max_concurrent={max_concurrent}"
        )

    async def _extract_single_pair(
        self,
        pair: Dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> Tuple[Dict[str, Any], Optional[RelationshipAnalysis]]:
        """
        Extract relationships for a single citation pair.

        Args:
            pair: Citation pair with citing/cited paper info
            semaphore: Semaphore for concurrency control

        Returns:
            Tuple of (pair, analysis_result)
        """
        async with semaphore:
            citing_paper = {
                "title": pair["citing_title"],
                "abstract": pair["citing_abstract"],
            }
            cited_paper = {
                "title": pair["cited_title"],
                "abstract": pair["cited_abstract"],
            }

            # Determine direction from citing paper's layer
            citing_layer = pair.get("citing_layer", 0)
            cited_layer = pair.get("cited_layer", 0)

            direction = determine_direction(citing_layer, cited_layer)

            # Get citation context if available
            citation_contexts = pair.get("citation_contexts")
            citation_intents = pair.get("citation_intents")

            # Format prompt based on direction
            prompt = format_prompt(
                citing_paper=citing_paper,
                cited_paper=cited_paper,
                direction=direction,
                citation_contexts=citation_contexts,
            )

            try:
                # Run async inference
                analysis = await self.llm_client.ainvoke(
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=prompt,
                    schema=RelationshipAnalysis,
                )

                if analysis and analysis.relationships:
                    logger.debug(
                        f"Extracted {len(analysis.relationships)} relationships: "
                        f"{pair['citing_id'][:8]}... -> {pair['cited_id'][:8]}..."
                    )
                    return (pair, analysis)
                else:
                    logger.debug(f"No relationships found for pair")
                    return (pair, None)

            except Exception as e:
                logger.error(
                    f"Extraction failed for {pair['citing_id'][:8]}... -> "
                    f"{pair['cited_id'][:8]}...: {e}"
                )
                return (pair, None)

    async def extract_batch_async(
        self,
        pairs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Extract relationships for a batch of citation pairs asynchronously.

        Args:
            pairs: List of citation pairs to process

        Returns:
            List of extraction results
        """
        semaphore = asyncio.Semaphore(self.max_concurrent)

        # Create async tasks for all pairs
        tasks = [self._extract_single_pair(pair, semaphore) for pair in pairs]

        # Execute with gather
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        extraction_results = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Task failed with exception: {result}")
                continue

            pair, analysis = result
            if analysis and analysis.relationships:
                extraction_results.append(
                    {
                        "citing_id": pair["citing_id"],
                        "cited_id": pair["cited_id"],
                        "relationships": [
                            r.model_dump() for r in analysis.relationships
                        ],
                    }
                )

        return extraction_results

    def _build_prompt_for_pair(self, pair: Dict[str, Any]) -> Dict[str, str]:
        """Build LLM prompt for a citation pair.

        Args:
            pair: Citation pair data from Neo4j

        Returns:
            Dictionary with system_prompt and user_prompt
        """
        direction = determine_direction(
            pair.get("citing_layer", 0),
            pair.get("cited_layer", 0)
        )

        user_prompt = format_prompt(
            citing_paper={
                "title": pair["citing_title"],
                "abstract": pair["citing_abstract"],
            },
            cited_paper={
                "title": pair["cited_title"],
                "abstract": pair["cited_abstract"],
            },
            direction=direction,
            citation_contexts=pair.get("citation_contexts"),
        )

        return {"system_prompt": SYSTEM_PROMPT, "user_prompt": user_prompt}

    def _save_relationships(
        self, pair: Dict[str, Any], analysis: RelationshipAnalysis
    ) -> int:
        """Save extracted relationships to Neo4j.

        Args:
            pair: Citation pair data (citing_id is newer, cited_id is older)
            analysis: Extracted relationship analysis

        Returns:
            Number of relationships saved
        """
        if not analysis or not analysis.relationships:
            return 0

        # citing_id is the newer paper, cited_id is the older paper
        return self.neo4j_client.save_multiple_relationships(
            newer_paper_id=pair["citing_id"],
            older_paper_id=pair["cited_id"],
            relationships=[r.model_dump() for r in analysis.relationships],
            extracted_by=f"vllm/{self.llm_client.config.model}",
        )

    async def extract_semantic_relationships(
        self,
        min_citation_count: int = 0,
        limit: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Extract relationships using batch processing for high throughput.

        Args:
            min_citation_count: Minimum citation count filter
            limit: Maximum total pairs to process (None = all)

        Returns:
            Dictionary with extraction statistics
        """
        # Get unprocessed pairs
        logger.info("Querying unprocessed citation pairs from Neo4j...")
        pairs = self.neo4j_client.get_unprocessed_citation_pairs(
            min_citation_count=min_citation_count,
            limit=limit,
        )

        if not pairs:
            logger.info("No unprocessed pairs found!")
            return {
                "total_pairs": 0,
                "processed": 0,
                "with_relationships": 0,
                "total_relationships": 0,
            }

        logger.info(
            f"Found {len(pairs)} unprocessed pairs "
            f"(batch_size={self.batch_size}, max_concurrent={self.max_concurrent})"
        )

        # Process in batches
        total_processed = 0
        total_with_relationships = 0
        total_relationships_saved = 0

        # Calculate total batches
        total_batches = (len(pairs) + self.batch_size - 1) // self.batch_size

        # Create progress bar
        with tqdm(
            total=len(pairs),
            desc="Extracting relationships",
            unit="pair",
            colour="green",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        ) as pbar:
            for batch_start in range(0, len(pairs), self.batch_size):
                batch_end = min(batch_start + self.batch_size, len(pairs))
                batch = pairs[batch_start:batch_end]
                batch_num = (batch_start // self.batch_size) + 1

                # Update progress bar description with batch info
                pbar.set_description(
                    f"Batch {batch_num}/{total_batches} | "
                    f"Rels: {total_relationships_saved} | "
                    f"Coverage: {total_with_relationships}/{total_processed}"
                )

                # Build prompts for batch
                prompts_list = [self._build_prompt_for_pair(pair) for pair in batch]

                # Process batch with LLM
                batch_results = await self.llm_client.abatch(
                    prompts=prompts_list,
                    schema=RelationshipAnalysis,
                    max_concurrency=self.max_concurrent,
                )

                # Save results
                batch_relationships = 0
                for pair, analysis in zip(batch, batch_results):
                    total_processed += 1
                    count = self._save_relationships(pair, analysis)
                    batch_relationships += count
                    if count > 0:
                        total_with_relationships += 1

                total_relationships_saved += batch_relationships

                # Update progress bar
                pbar.update(len(batch))

                # Log batch completion
                logger.debug(
                    f"Batch {batch_num}/{total_batches} complete: "
                    f"{batch_relationships} relationships saved"
                )

        # Final statistics
        stats = {
            "total_pairs": len(pairs),
            "processed": total_processed,
            "with_relationships": total_with_relationships,
            "total_relationships": total_relationships_saved,
        }

        pct = (
            (stats["with_relationships"] / stats["processed"] * 100)
            if stats["processed"] > 0
            else 0
        )
        logger.info(
            f"\n{'='*80}\n"
            f"Extraction complete!\n"
            f"  Total pairs: {stats['total_pairs']}\n"
            f"  Processed: {stats['processed']}\n"
            f"  With relationships: {stats['with_relationships']} ({pct:.1f}%)\n"
            f"  Total relationships: {stats['total_relationships']}\n"
            f"{'='*80}"
        )

        return stats

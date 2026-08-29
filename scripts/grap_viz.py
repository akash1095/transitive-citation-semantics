#!/usr/bin/env python3
"""
Advanced Citation Graph Visualization

Creates beautiful, publication-quality visualizations of citation graphs with:
- Color coding by layer (darker = older papers)
- Node sizing by citation count
- Edge coloring by relationship type
- Multiple output formats (PNG, HTML, GraphML)
- Flexible filtering and sampling

Usage:
    # Basic usage - all relationships
    python scripts/visualize_citation_graph.py

    # Exclude specific relationships
    python scripts/visualize_citation_graph.py --exclude BENCHMARKS

    # Interactive HTML
    python scripts/visualize_citation_graph.py --interactive

    # Custom sampling
    python scripts/visualize_citation_graph.py --sample-per-layer 15 --max-total 300

    # For specific seed database
    python scripts/visualize_citation_graph.py --seed vit --port 7688
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as mpatches

# Visualization
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# Neo4j
from neo4j import GraphDatabase

# Interactive visualization
from pyvis.network import Network

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
from loguru import logger

load_dotenv()

# Configure matplotlib
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10


class CitationGraphVisualizer:
    """
    Advanced visualization for citation graphs with semantic relationships.

    Features:
    - Layer-based coloring (darker = older papers)
    - Citation-based sizing
    - Relationship-based edge coloring
    - Hierarchical layout by layers
    - Multiple output formats
    """

    # Relationship types
    ALL_RELATIONSHIPS = [
        "BUILDS_UPON",
        "ORIGINATES",
        "ADVANCES",
        "TRANSFERS",
        "INVESTIGATES",
        "BENCHMARKS",
    ]

    # Color schemes
    LAYER_COLORS = {
        -2: "#1A1A2E",  # Very dark blue (oldest)
        -1: "#16213E",  # Dark blue
        0: "#E74C3C",  # Bright red (seed paper)
        1: "#3498DB",  # Light blue
        2: "#1ABC9C",  # Turquoise (newest)
        3: "#2ECC71",  # Green
    }

    RELATIONSHIP_COLORS = {
        "BUILDS_UPON": "#E74C3C",  # Red
        "ORIGINATES": "#9B59B6",  # Purple
        "ADVANCES": "#3498DB",  # Blue
        "TRANSFERS": "#F39C12",  # Orange
        "INVESTIGATES": "#27AE60",  # Green
        "BENCHMARKS": "#95A5A6",  # Grey
    }

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: Optional[str] = "your_password",
        database: str = "neo4j",
    ):
        """
        Initialize visualizer with Neo4j connection.

        Args:
            uri: Neo4j URI
            user: Neo4j username
            password: Neo4j password (defaults to env variable)
            database: Neo4j database name
        """
        # password = password or os.getenv("NEO4J_PASSWORD", "password")
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database
        logger.info(f"Connected to Neo4j at {uri}")

    def close(self):
        """Close Neo4j connection."""
        self.driver.close()
        logger.info("Closed Neo4j connection")

    def fetch_graph_data(
        self,
        relationship_types: Optional[List[str]] = None,
        sample_per_layer: int = 10,
        max_total: int = 200,
        exclude_relationships: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Fetch graph data from Neo4j with intelligent sampling.

        Args:
            relationship_types: List of relationship types to include
            sample_per_layer: Number of papers to sample per layer
            max_total: Maximum total nodes
            exclude_relationships: Relationships to exclude

        Returns:
            Dict with 'nodes' and 'edges' keys
        """
        # Determine relationship types
        if relationship_types is None:
            relationship_types = self.ALL_RELATIONSHIPS.copy()

        if exclude_relationships:
            relationship_types = [
                r for r in relationship_types if r not in exclude_relationships
            ]

        logger.info(f"Fetching graph with relationships: {relationship_types}")

        query = """
        // Get evenly distributed sample across layers
        MATCH (p:Paper)
        WHERE p.layer IS NOT NULL
        WITH p.layer AS layer, collect(p) AS papers
        WITH layer, papers, size(papers) AS layer_size
        ORDER BY layer
        
        // Sample papers from each layer
        WITH layer, 
             CASE 
                WHEN size(papers) <= $sample_per_layer THEN papers
                ELSE papers[0..toInteger($sample_per_layer)]
             END AS sampled_papers
        UNWIND sampled_papers AS paper
        
        // Get relationships between papers (both sampled and their connections)
        OPTIONAL MATCH (paper)-[r]->(target:Paper)
        WHERE type(r) IN $rel_types
        
        RETURN 
            paper.id AS source_id,
            paper.title AS source_title,
            paper.layer AS source_layer,
            paper.citation_count AS source_citations,
            paper.year AS source_year,
            target.id AS target_id,
            target.title AS target_title,
            target.layer AS target_layer,
            target.citation_count AS target_citations,
            target.year AS target_year,
            type(r) AS rel_type
        LIMIT $max_total
        """

        with self.driver.session(database=self.database) as session:
            result = session.run(
                query,
                rel_types=relationship_types,
                sample_per_layer=sample_per_layer,
                max_total=max_total,
            )

            nodes = {}
            edges = []

            for record in result:
                # Add source node
                source_id = record["source_id"]
                if source_id and source_id not in nodes:
                    nodes[source_id] = {
                        "id": source_id,
                        "title": record["source_title"] or "Unknown",
                        "layer": (
                            record["source_layer"]
                            if record["source_layer"] is not None
                            else 0
                        ),
                        "citations": record["source_citations"] or 0,
                        "year": record["source_year"],
                    }

                # Add target node and edge
                target_id = record["target_id"]
                if target_id:
                    if target_id not in nodes:
                        nodes[target_id] = {
                            "id": target_id,
                            "title": record["target_title"] or "Unknown",
                            "layer": (
                                record["target_layer"]
                                if record["target_layer"] is not None
                                else 0
                            ),
                            "citations": record["target_citations"] or 0,
                            "year": record["target_year"],
                        }

                    if record["rel_type"]:
                        edges.append(
                            {
                                "source": source_id,
                                "target": target_id,
                                "type": record["rel_type"],
                            }
                        )

        logger.info(f"Fetched {len(nodes)} nodes and {len(edges)} edges")
        return {"nodes": nodes, "edges": edges}

    def create_networkx_graph(self, data: Dict[str, Any]) -> nx.DiGraph:
        """
        Convert data to NetworkX directed graph.

        Args:
            data: Dict with 'nodes' and 'edges'

        Returns:
            NetworkX DiGraph
        """
        G = nx.DiGraph()

        # Add nodes with attributes
        for node_id, attrs in data["nodes"].items():
            G.add_node(node_id, **attrs)

        # Add edges with relationship type
        for edge in data["edges"]:
            G.add_edge(edge["source"], edge["target"], relationship=edge["type"])

        return G

    def visualize_static(
        self,
        output_path: str = "citation_graph.png",
        relationship_types: Optional[List[str]] = None,
        sample_per_layer: int = 10,
        exclude_relationships: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (20, 14),
        show_labels: bool = True,
        layout: str = "hierarchical",
    ):
        """
        Create publication-quality static visualization.

        Args:
            output_path: Output PNG file path
            relationship_types: Relationships to include
            sample_per_layer: Papers per layer
            exclude_relationships: Relationships to exclude
            figsize: Figure size (width, height)
            show_labels: Whether to show node labels
            layout: Layout algorithm ('hierarchical', 'spring', 'circular')
        """
        logger.info(f"Creating static visualization: {output_path}")

        # Fetch data
        data = self.fetch_graph_data(
            relationship_types=relationship_types,
            sample_per_layer=sample_per_layer,
            exclude_relationships=exclude_relationships,
        )

        if not data["nodes"]:
            logger.error("No data found!")
            return

        # Create NetworkX graph
        G = self.create_networkx_graph(data)

        # Calculate layout
        logger.info(f"Calculating {layout} layout...")
        if layout == "hierarchical":
            pos = self._hierarchical_layout_by_layer(G)
        elif layout == "spring":
            pos = nx.spring_layout(G, k=0.5, iterations=50, seed=42)
        elif layout == "circular":
            pos = nx.circular_layout(G)
        else:
            pos = self._hierarchical_layout_by_layer(G)

        # Prepare node colors and sizes
        node_list = list(G.nodes())
        layers = [G.nodes[node].get("layer", 0) for node in node_list]
        node_colors = [self._get_layer_color(layer) for layer in layers]

        # Node sizes based on citation count
        citations = [G.nodes[node].get("citations", 0) for node in node_list]
        max_citations = max(citations) if citations and max(citations) > 0 else 1
        node_sizes = [300 + (c / max_citations * 700) for c in citations]

        # Create figure
        fig, ax = plt.subplots(figsize=figsize, facecolor="white")

        # Draw edges with colors by relationship type
        logger.info("Drawing graph...")
        edge_colors = []
        edge_widths = []

        for u, v, data in G.edges(data=True):
            rel_type = data.get("relationship", "UNKNOWN")
            edge_colors.append(self._get_relationship_color(rel_type))
            # Thicker edges for important relationships
            edge_widths.append(2.0 if rel_type in ["BUILDS_UPON", "ADVANCES"] else 1.2)

        # Draw edges
        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            edge_color=edge_colors,
            width=edge_widths,
            alpha=0.6,
            arrowsize=20,
            arrowstyle="->",
            connectionstyle="arc3,rad=0.1",
        )

        # Draw nodes
        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            nodelist=node_list,
            node_color=node_colors,
            node_size=node_sizes,
            alpha=0.9,
            linewidths=2,
            edgecolors="white",
        )

        # Draw labels if requested
        if show_labels:
            labels = {}
            for node in node_list:
                title = G.nodes[node].get("title", "Unknown")
                # Truncate long titles
                labels[node] = title[:30] + "..." if len(title) > 30 else title

            nx.draw_networkx_labels(
                G,
                pos,
                labels,
                ax=ax,
                font_size=7,
                font_weight="bold",
                font_color="black",
            )

        # Create legend for layers
        unique_layers = sorted(set(layers))
        layer_patches = []
        for layer in unique_layers:
            color = self._get_layer_color(layer)
            label = f"Layer {layer:+d}" if layer != 0 else "Layer 0 (Seed)"
            patch = mpatches.Patch(color=color, label=label)
            layer_patches.append(patch)

        legend1 = ax.legend(
            handles=layer_patches,
            loc="upper left",
            title="Paper Layers",
            fontsize=10,
            title_fontsize=12,
            framealpha=0.9,
        )

        # Create legend for relationships
        rel_types_used = set(edge["type"] for edge in data["edges"])
        if rel_types_used:
            rel_patches = []
            for rel_type in sorted(rel_types_used):
                color = self._get_relationship_color(rel_type)
                patch = mpatches.Patch(color=color, label=rel_type)
                rel_patches.append(patch)

            legend2 = ax.legend(
                handles=rel_patches,
                loc="upper right",
                title="Relationship Types",
                fontsize=9,
                title_fontsize=11,
                framealpha=0.9,
            )
            ax.add_artist(legend1)  # Re-add first legend

        # Title and stats
        stats_text = (
            f"Nodes: {len(G.nodes())} | Edges: {len(G.edges())} | "
            f"Density: {nx.density(G):.3f}"
        )

        ax.set_title(
            "Citation Graph with Semantic Relationships\n"
            "Node Color = Layer | Node Size = Citation Count\n"
            f"{stats_text}",
            fontsize=16,
            fontweight="bold",
            pad=20,
        )
        ax.axis("off")
        plt.tight_layout()

        # Save
        logger.info(f"Saving to {output_path}...")
        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
        )
        logger.success(f"✅ Saved visualization to {output_path}")
        plt.close()

    def visualize_interactive(
        self,
        output_path: str = "citation_graph_interactive.html",
        relationship_types: Optional[List[str]] = None,
        sample_per_layer: int = 10,
        exclude_relationships: Optional[List[str]] = None,
    ):
        """
        Create interactive HTML visualization using Pyvis.

        Args:
            output_path: Output HTML file path
            relationship_types: Relationships to include
            sample_per_layer: Papers per layer
            exclude_relationships: Relationships to exclude
        """
        logger.info(f"Creating interactive visualization: {output_path}")

        # Fetch data
        data = self.fetch_graph_data(
            relationship_types=relationship_types,
            sample_per_layer=sample_per_layer,
            exclude_relationships=exclude_relationships,
        )

        if not data["nodes"]:
            logger.error("No data found!")
            return

        # Create Pyvis network
        net = Network(
            height="900px",
            width="100%",
            bgcolor="#222222",
            font_color="white",
            directed=True,
            notebook=False,
        )

        # Configure physics
        net.barnes_hut(
            gravity=-80000,
            central_gravity=0.3,
            spring_length=250,
            spring_strength=0.001,
            damping=0.09,
        )

        # Add nodes
        for node_id, attrs in data["nodes"].items():
            layer = attrs.get("layer", 0)
            title = attrs.get("title", "Unknown")
            citations = attrs.get("citations", 0)
            year = attrs.get("year", "N/A")

            # Node color based on layer
            color = self._get_layer_color_hex(layer)

            # Node size based on citations
            size = 25 + (citations / 100) * 20
            size = min(size, 60)  # Cap at 60

            # Hover info
            hover_text = (
                f"<b>{title[:80]}</b><br>"
                f"Layer: {layer}<br>"
                f"Citations: {citations}<br>"
                f"Year: {year}"
            )

            net.add_node(
                node_id, label=title[:40], title=hover_text, color=color, size=size
            )

        # Add edges
        for edge in data["edges"]:
            rel_type = edge["type"]
            color = self._get_relationship_color_hex(rel_type)

            net.add_edge(
                edge["source"], edge["target"], title=rel_type, color=color, width=2
            )

        # Add buttons for physics control
        net.show_buttons(filter_=["physics"])

        # Save
        net.save_graph(output_path)
        logger.success(f"✅ Interactive visualization saved to {output_path}")
        logger.info(f"🌐 Open in browser: file://{Path(output_path).absolute()}")

    def export_graphml(
        self,
        output_path: str = "citation_graph.graphml",
        relationship_types: Optional[List[str]] = None,
        sample_per_layer: int = 10,
        exclude_relationships: Optional[List[str]] = None,
    ):
        """
        Export graph to GraphML format for use in other tools (Gephi, Cytoscape, etc).

        Args:
            output_path: Output GraphML file path
            relationship_types: Relationships to include
            sample_per_layer: Papers per layer
            exclude_relationships: Relationships to exclude
        """
        logger.info(f"Exporting to GraphML: {output_path}")

        # Fetch data
        data = self.fetch_graph_data(
            relationship_types=relationship_types,
            sample_per_layer=sample_per_layer,
            exclude_relationships=exclude_relationships,
        )

        if not data["nodes"]:
            logger.error("No data found!")
            return

        # Create NetworkX graph
        G = self.create_networkx_graph(data)

        # Export
        nx.write_graphml(G, output_path)
        logger.success(f"✅ Exported GraphML to {output_path}")

    def _hierarchical_layout_by_layer(
        self, G: nx.DiGraph
    ) -> Dict[str, Tuple[float, float]]:
        """
        Create hierarchical layout organized by layers.

        Args:
            G: NetworkX graph

        Returns:
            Dict mapping node IDs to (x, y) positions
        """
        from collections import defaultdict

        # Group nodes by layer
        layers_dict = defaultdict(list)
        for node in G.nodes():
            layer = G.nodes[node].get("layer", 0)
            layers_dict[layer].append(node)

        pos = {}
        sorted_layers = sorted(layers_dict.keys())

        if not sorted_layers:
            return nx.spring_layout(G)

        # Vertical spacing between layers
        layer_height = 1.0 / (len(sorted_layers) + 1)

        for idx, layer in enumerate(sorted_layers):
            nodes_in_layer = layers_dict[layer]
            num_nodes = len(nodes_in_layer)

            # Horizontal spacing
            if num_nodes == 1:
                x_positions = [0.5]
            else:
                x_positions = np.linspace(0.05, 0.95, num_nodes)

            # Y position for this layer (top to bottom)
            y = 1.0 - (idx + 1) * layer_height

            for node, x in zip(nodes_in_layer, x_positions):
                # Add small random jitter to avoid perfect overlaps
                x_jitter = np.random.uniform(-0.015, 0.015)
                y_jitter = np.random.uniform(-0.015, 0.015)
                pos[node] = (x + x_jitter, y + y_jitter)

        return pos

    def _get_layer_color(self, layer: int) -> str:
        """Get RGB color for a layer."""
        return self.LAYER_COLORS.get(layer, "#95A5A6")

    def _get_layer_color_hex(self, layer: int) -> str:
        """Get hex color for a layer."""
        return self.LAYER_COLORS.get(layer, "#95A5A6")

    def _get_relationship_color(self, rel_type: str) -> str:
        """Get RGB color for relationship type."""
        return self.RELATIONSHIP_COLORS.get(rel_type, "#BDC3C7")

    def _get_relationship_color_hex(self, rel_type: str) -> str:
        """Get hex color for relationship type."""
        return self.RELATIONSHIP_COLORS.get(rel_type, "#BDC3C7")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Visualize citation graphs with semantic relationships",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create all visualizations
  python scripts/visualize_citation_graph.py
  
  # Exclude BENCHMARKS relationship
  python scripts/visualize_citation_graph.py --exclude BENCHMARKS
  
  # Only interactive visualization
  python scripts/visualize_citation_graph.py --interactive --no-static
  
  # Custom sampling
  python scripts/visualize_citation_graph.py --sample-per-layer 15 --max-total 300
  
  # For ViT database on port 7688
  python scripts/visualize_citation_graph.py --seed vit --port 7688
        """,
    )

    # Connection arguments
    parser.add_argument(
        "--uri",
        default="bolt://localhost:7687",
        help="Neo4j URI (default: bolt://localhost:7687)",
    )
    parser.add_argument("--port", type=int, help="Neo4j port (overrides URI port)")
    parser.add_argument(
        "--user", default="neo4j", help="Neo4j username (default: neo4j)"
    )
    parser.add_argument(
        "--password", help="Neo4j password (default: from NEO4J_PASSWORD env)"
    )
    parser.add_argument(
        "--seed",
        choices=["deberta", "vit"],
        help="Use preset seed configuration (deberta=7687, vit=7688)",
    )

    # Filtering arguments
    parser.add_argument(
        "--include",
        nargs="+",
        choices=CitationGraphVisualizer.ALL_RELATIONSHIPS,
        help="Include only these relationship types",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        choices=CitationGraphVisualizer.ALL_RELATIONSHIPS,
        help="Exclude these relationship types",
    )

    # Sampling arguments
    parser.add_argument(
        "--sample-per-layer",
        type=int,
        default=10,
        help="Papers to sample per layer (default: 10)",
    )
    parser.add_argument(
        "--max-total", type=int, default=200, help="Maximum total nodes (default: 200)"
    )

    # Output arguments
    parser.add_argument(
        "--output-dir",
        default="data/visualizations",
        help="Output directory (default: data/visualizations)",
    )
    parser.add_argument(
        "--prefix", default="graph", help="Output file prefix (default: graph)"
    )

    # Visualization type arguments
    parser.add_argument(
        "--static",
        action="store_true",
        default=True,
        help="Create static PNG visualization (default: True)",
    )
    parser.add_argument(
        "--no-static",
        action="store_false",
        dest="static",
        help="Skip static visualization",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Create interactive HTML visualization",
    )
    parser.add_argument(
        "--graphml", action="store_true", help="Export to GraphML format"
    )

    # Static visualization arguments
    parser.add_argument(
        "--layout",
        choices=["hierarchical", "spring", "circular"],
        default="hierarchical",
        help="Layout algorithm (default: hierarchical)",
    )
    parser.add_argument(
        "--no-labels", action="store_false", dest="show_labels", help="Hide node labels"
    )
    parser.add_argument(
        "--figsize",
        nargs=2,
        type=int,
        default=[20, 14],
        help="Figure size (width height) (default: 20 14)",
    )

    args = parser.parse_args()

    # Setup logging
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{message}</level>",
    )

    print("=" * 70)
    print("🎨 Citation Graph Visualizer")
    print("=" * 70)

    # Determine URI
    uri = args.uri
    if args.seed:
        port = 7687 if args.seed == "deberta" else 7688
        uri = f"bolt://localhost:{port}"
        logger.info(f"Using {args.seed} preset: {uri}")
    elif args.port:
        uri = f"bolt://localhost:{args.port}"

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")

    # Initialize visualizer
    visualizer = CitationGraphVisualizer(
        uri=uri, user=args.user, password=args.password
    )

    try:
        # Determine relationship types
        relationship_types = args.include if args.include else None
        exclude_relationships = args.exclude if args.exclude else None

        if exclude_relationships:
            logger.info(f"Excluding relationships: {exclude_relationships}")
            suffix = "_no_" + "_".join(exclude_relationships).lower()
        elif relationship_types:
            logger.info(f"Including only: {relationship_types}")
            suffix = "_only_" + "_".join(relationship_types).lower()
        else:
            logger.info("Including all relationships")
            suffix = "_all"

        # Create visualizations
        if args.static:
            output_path = output_dir / f"{args.prefix}{suffix}.png"
            visualizer.visualize_static(
                output_path=str(output_path),
                relationship_types=relationship_types,
                sample_per_layer=args.sample_per_layer,
                exclude_relationships=exclude_relationships,
                figsize=tuple(args.figsize),
                show_labels=args.show_labels,
                layout=args.layout,
            )

        if args.interactive:
            output_path = output_dir / f"{args.prefix}{suffix}_interactive.html"
            visualizer.visualize_interactive(
                output_path=str(output_path),
                relationship_types=relationship_types,
                sample_per_layer=args.sample_per_layer,
                exclude_relationships=exclude_relationships,
            )

        if args.graphml:
            output_path = output_dir / f"{args.prefix}{suffix}.graphml"
            visualizer.export_graphml(
                output_path=str(output_path),
                relationship_types=relationship_types,
                sample_per_layer=args.sample_per_layer,
                exclude_relationships=exclude_relationships,
            )

        print("=" * 70)
        print("✅ All visualizations completed successfully!")
        print("=" * 70)

    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
    finally:
        visualizer.close()


if __name__ == "__main__":
    main()

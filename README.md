# Transitive Citation Semantics

A framework for analyzing how semantic relationship types propagate across citation generations in scientific literature. Constructs five-layer citation graphs (L-2 through L+2) and classifies relationships using direction-aware Large Language Models.

## 📋 Overview

This framework enables researchers to:

- **Build multi-layer citation graphs** from a seed paper (L-2 to L+2)
- **Extract semantic relationships** between papers using LLMs (Llama 3.1, Qwen)
- **Store and query** citation data in a Neo4j knowledge graph
- **Evaluate relationship quality** using Claude Sonnet 4.5
- **Visualize** citation networks and relationship propagation

### Key Features

- 🔍 **5-Layer Citation Graph**: L-2 (references of references) → L0 (seed) → L+2 (citations of citations)
- 🧠 **LLM-Powered Relationship Extraction**: Direction-aware semantic classification
- 📊 **Neo4j Knowledge Graph**: Primary data store for citations and relationships
- 🎯 **Automated Pipeline**: Fully automated from seed paper to evaluation
- 💻 **Dual Interface**: CLI for automation, Jupyter notebooks for exploration

## 🏗️ Repository Structure

```
transitive-citation-semantics/
├── citation_semantics/              # Main package
│   ├── citation_graph/              # Citation graph construction
│   │   ├── graph_builder.py         # Build 5-layer citation graph (L-2 to L+2)
│   │   └── traversal.py             # Graph traversal utilities
│   │
│   ├── knowledge_graph/             # Neo4j knowledge graph (PRIMARY)
│   │   ├── neo4j_client.py          # Neo4j connection & operations
│   │   ├── schema.py                # Graph schema definitions
│   │   ├── queries.py               # Cypher query templates
│   │   └── visualizer.py            # Graph visualization
│   │
│   ├── data_sources/                # Data acquisition
│   │   ├── semantic_scholar.py      # Semantic Scholar API client
│   │   └── cache_manager.py         # Local caching
│   │
│   ├── relationship/                # Semantic relationship extraction
│   │   ├── extractor.py             # Main extraction logic
│   │   ├── llm_client.py            # LLM client (Ollama/Groq)
│   │   ├── prompts.py               # Prompt templates
│   │   └── types.py                 # Relationship type definitions
│   │
│   ├── evaluation/                  # Evaluation framework
│   │   ├── evaluator.py             # Evaluation orchestrator
│   │   ├── metrics.py               # Evaluation metrics
│   │   └── anthropic_client.py      # Claude Sonnet 4.5 client
│   │
│   ├── utils/                       # Utilities
│   │   ├── logger.py                # Logging setup
│   │   └── helpers.py               # Helper functions
│   │
│   ├── config.py                    # Configuration management
│   └── cli.py                       # CLI interface
│
├── notebooks/                       # Jupyter notebooks
│   ├── 01_quick_start.ipynb
│   ├── 02_build_citation_graph.ipynb
│   ├── 03_extract_relationships.ipynb
│   ├── 04_evaluate_results.ipynb
│   ├── 05_visualize_knowledge_graph.ipynb
│   └── examples/
│
├── data/                            # Data directory
│   ├── raw/                         # Raw API data
│   ├── processed/                   # Processed graphs
│   ├── cache/                       # API cache
│   └── exports/                     # Results
│
├── tests/                           # Unit tests
├── scripts/                         # Automation scripts
├── configs/                         # Configuration files
│   ├── default.yaml
│   ├── llm_models.yaml
│   └── relationship_types.yaml
│
├── docker-compose.yaml              # Neo4j setup
├── pyproject.toml                   # Poetry dependencies
├── .env.example                     # Environment template
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- **Python 3.12+**
- **Neo4j database** (5.x recommended)
- **Semantic Scholar API key** (recommended for higher rate limits)
- **LLM Provider**: Ollama (local) or Groq (API)
- **Anthropic API key** (for evaluation with Claude Sonnet 4.5)

### Installation

1. **Clone the repository:**

```bash
git clone https://github.com/yourusername/transitive-citation-semantics.git
cd transitive-citation-semantics
```

2. **Install dependencies using Poetry:**

```bash
poetry install
```

Or with pip:

```bash
pip install -e .
```

3. **Set up environment variables:**

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
# Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password

# Semantic Scholar
SEMANTIC_SCHOLAR_API_KEY=your_api_key

# LLM (choose one)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b

# Or use Groq
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant

# Evaluation
ANTHROPIC_API_KEY=your_anthropic_api_key
```

4. **Start Neo4j using Docker Compose:**

```bash
docker-compose up -d neo4j
```

5. **Install Ollama (if using local LLM):**

```bash
# Install Ollama from https://ollama.ai
ollama pull llama3.1:8b
# or
ollama pull qwen2.5:7b
```

## 📖 Usage

### Command Line Interface (CLI)

**Build a complete citation graph and extract relationships:**

```bash
# Run the full pipeline
citation-semantics run \
  --seed-paper "10.1234/example" \
  --backward-layers 2 \
  --forward-layers 2 \
  --extract-relationships \
  --evaluate

# Or run individual steps
citation-semantics build --seed-paper "10.1234/example" --layers 2
citation-semantics extract --model ollama/llama3.1:8b
citation-semantics evaluate --evaluator anthropic/claude-sonnet-4.5
```

**CLI Commands:**

- `build`: Build multi-layer citation graph
- `extract`: Extract semantic relationships
- `evaluate`: Evaluate extraction quality
- `run`: Run complete pipeline
- `query`: Query the knowledge graph
- `visualize`: Visualize citation network

### Python API

**Build Citation Graph:**

```python
from citation_semantics.citation_graph import CitationGraphBuilder
from citation_semantics.knowledge_graph import Neo4jClient

# Initialize
builder = CitationGraphBuilder(seed_paper_id="10.1234/example")

# Build 5-layer graph (L-2 to L+2)
graph = builder.build_layers(backward=2, forward=2)

# Graph is automatically stored in Neo4j
print(f"Built graph with {graph.num_papers} papers")
```

**Extract Relationships:**

```python
from citation_semantics.relationship import RelationshipExtractor

# Initialize extractor
extractor = RelationshipExtractor(
    model="ollama/llama3.1:8b",
    temperature=0.1
)

# Extract relationships for all paper pairs
relationships = extractor.extract_all(graph)

# Or extract for specific layer transitions
l0_to_l1 = extractor.extract_layer_relationships(
    layer_from=0,
    layer_to=1
)
```

**Query Knowledge Graph:**

```python
from citation_semantics.knowledge_graph import Neo4jClient

kg = Neo4jClient()

# Get all papers in a specific layer
l1_papers = kg.get_papers_by_layer(layer=1)

# Get relationships between layers
relationships = kg.get_layer_relationships(
    layer_from=0,
    layer_to=1
)

# Find relationship propagation paths
paths = kg.find_relationship_paths(
    start_paper="10.1234/example",
    relationship_type="extends",
    max_depth=3
)
```

### Jupyter Notebooks

Explore the framework interactively:

```bash
jupyter notebook notebooks/01_quick_start.ipynb
```

**Available notebooks:**
1. `01_quick_start.ipynb` - Quick introduction
2. `02_build_citation_graph.ipynb` - Build citation graphs
3. `03_extract_relationships.ipynb` - Extract relationships
4. `04_evaluate_results.ipynb` - Evaluate results
5. `05_visualize_knowledge_graph.ipynb` - Visualize graphs

## 🔍 Core Features

### 1. Multi-Layer Citation Graph Construction

The framework builds a 5-layer citation graph centered on a seed paper:

- **L0**: Seed paper (starting point)
- **L-1**: Papers referenced by seed paper
- **L-2**: Papers referenced by L-1 papers
- **L+1**: Papers citing the seed paper
- **L+2**: Papers citing L+1 papers

#### Step-by-Step Collection Process

```
1. Start with Seed Paper (L0)
   └─> Add to Neo4j with layer=0

2. Build Backward Layers (References):

   L-1: Get references OF seed paper
   └─> For each reference:
       ├─> Add paper to Neo4j with layer=-1
       └─> Add CITES relationship (reference ← seed)

   L-2: Get references OF L-1 papers
   └─> For each L-1 paper:
       └─> Get its references
           └─> For each reference:
               ├─> Add paper to Neo4j with layer=-2
               └─> Add CITES relationship (L-2 paper ← L-1 paper)

3. Build Forward Layers (Citations):

   L+1: Get citations OF seed paper
   └─> For each citation:
       ├─> Add paper to Neo4j with layer=+1
       └─> Add CITES relationship (citation → seed)

   L+2: Get citations OF L+1 papers
   └─> For each L+1 paper:
       └─> Get its citations
           └─> For each citation:
               ├─> Add paper to Neo4j with layer=+2
               └─> Add CITES relationship (L+2 paper → L+1 paper)
```

**Example:** For a seed paper with 50 references and 100 citations, limiting to 100 papers per layer:
- **L-2**: ~100 papers (50 L-1 papers × 2 refs each)
- **L-1**: 50 papers (references of seed)
- **L0**: 1 paper (seed)
- **L+1**: 100 papers (citations of seed)
- **L+2**: ~100 papers (100 L+1 papers × 1 citation each)
- **Total**: ~351 papers across 5 layers

### 2. Semantic Relationship Extraction

**Relationship Types:**
- `extends`: Builds upon methods/findings
- `applies`: Applies methods to new domains
- `critiques`: Challenges findings/methods
- `surveys`: Reviews as part of literature
- `compares`: Compares approaches
- `uses_dataset`: Uses introduced datasets
- `motivates`: Provides motivation
- `provides_background`: Foundational knowledge
- `similar_approach`: Similar methodology
- `contradicts`: Refutes findings

### 3. Neo4j Knowledge Graph

**Primary data store with rich schema:**

```cypher
# Nodes
(:Paper {
  paper_id: String,
  title: String,
  abstract: String,
  year: Integer,
  venue: String,
  layer: Integer,  // L-2 to L+2
  citation_count: Integer
})

(:Author {author_id: String, name: String})
(:Venue {venue_id: String, name: String})

# Relationships
(:Paper)-[:CITES {layer_from: Integer, layer_to: Integer}]->(:Paper)
(:Paper)-[:HAS_RELATIONSHIP {
  type: String,           // extends, applies, etc.
  confidence: Float,      // 0.0 to 1.0
  direction: String,      // forward, backward, bidirectional
  extracted_by: String    // LLM model used
}]->(:Paper)
(:Paper)-[:AUTHORED_BY {order: Integer}]->(:Author)
(:Paper)-[:PUBLISHED_IN]->(:Venue)
```

### 4. LLM-Powered Analysis

- **Extraction**: Llama 3.1 8B, Qwen 2.5 7B (via Ollama/Groq)
- **Evaluation**: Claude Sonnet 4.5 (via Anthropic)
- **Direction-aware**: Considers citation direction in classification
- **Configurable**: Custom prompts and relationship types

### 5. Automated Pipeline

- Single command execution
- Automatic caching to avoid redundant API calls
- Progress tracking and error handling
- Resumable workflows
- Batch processing support

## 🔧 Configuration

### Environment Variables

| Variable                    | Description                      | Default                    |
|-----------------------------|----------------------------------|----------------------------|
| `NEO4J_URI`                 | Neo4j connection URI             | `bolt://localhost:7687`    |
| `NEO4J_USER`                | Neo4j username                   | `neo4j`                    |
| `NEO4J_PASSWORD`            | Neo4j password                   | -                          |
| `SEMANTIC_SCHOLAR_API_KEY`  | Semantic Scholar API key         | -                          |
| `OLLAMA_BASE_URL`           | Ollama server URL                | `http://localhost:11434`   |
| `OLLAMA_MODEL`              | Ollama model name                | `llama3.1:8b`              |
| `GROQ_API_KEY`              | Groq API key                     | -                          |
| `GROQ_MODEL`                | Groq model name                  | `llama-3.1-8b-instant`     |
| `ANTHROPIC_API_KEY`         | Anthropic API key                | -                          |
| `ANTHROPIC_MODEL`           | Anthropic model name             | `claude-sonnet-4.5`        |
| `LOG_LEVEL`                 | Logging level                    | `INFO`                     |
| `CACHE_ENABLED`             | Enable API caching               | `true`                     |

### Configuration Files

**`configs/default.yaml`**: Main configuration
- Citation graph settings (layers, max papers)
- Neo4j connection settings
- LLM provider settings
- Caching and logging

**`configs/llm_models.yaml`**: LLM model configurations
- Model-specific parameters
- Context windows
- Recommended use cases

**`configs/relationship_types.yaml`**: Relationship type definitions
- Type descriptions and examples
- Direction specifications
- Confidence thresholds

## 🧪 Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run specific test modules
pytest tests/test_citation_graph.py
pytest tests/test_knowledge_graph.py

# Run with coverage
pytest --cov=citation_semantics tests/
```

## 📊 Example Workflow

### Complete Pipeline Example

```python
from citation_semantics import Config
from citation_semantics.citation_graph import CitationGraphBuilder
from citation_semantics.relationship import RelationshipExtractor
from citation_semantics.evaluation import Evaluator
from citation_semantics.knowledge_graph import Neo4jClient

# 1. Load configuration
config = Config.from_yaml("configs/default.yaml")

# 2. Build citation graph
builder = CitationGraphBuilder(
    seed_paper_id="10.1234/example",
    config=config
)
graph = builder.build_layers(backward=2, forward=2)
print(f"Built graph with {graph.num_papers} papers across 5 layers")

# 3. Extract relationships
extractor = RelationshipExtractor(
    model="ollama/llama3.1:8b",
    config=config
)
relationships = extractor.extract_all(graph)
print(f"Extracted {len(relationships)} relationships")

# 4. Evaluate results
evaluator = Evaluator(
    model="anthropic/claude-sonnet-4.5",
    config=config
)
metrics = evaluator.evaluate(relationships, ground_truth=None)
print(f"Evaluation metrics: {metrics}")

# 5. Query knowledge graph
kg = Neo4jClient(config=config)
paths = kg.find_relationship_paths(
    start_paper="10.1234/example",
    relationship_type="extends",
    max_depth=3
)
print(f"Found {len(paths)} propagation paths")
```

## 🐛 Troubleshooting

**Neo4j connection errors:**
- Verify Neo4j is running: `docker-compose ps`
- Check credentials in `.env` file
- Ensure ports 7474 and 7687 are accessible

**Ollama connection errors:**
- Ensure Ollama is running: `ollama serve`
- Verify model is installed: `ollama list`
- Check `OLLAMA_BASE_URL` in `.env`

**API rate limits:**
- Use Semantic Scholar API key for higher limits
- Adjust `rate_limit_delay` in `configs/default.yaml`
- Enable caching to reduce API calls

**Memory issues:**
- Reduce `max_papers_per_layer` in config
- Process layers sequentially instead of in parallel
- Increase Docker memory allocation for Neo4j

## 🗺️ Research Workflow

This framework supports the following research workflow:

1. **Select Seed Paper**: Choose a foundational paper in your domain
2. **Build Citation Graph**: Construct L-2 to L+2 layers
3. **Extract Relationships**: Classify semantic relationships using LLMs
4. **Analyze Propagation**: Study how relationships propagate across layers
5. **Evaluate Quality**: Validate extraction quality with Claude Sonnet 4.5
6. **Visualize Results**: Create network visualizations
7. **Export Findings**: Export data for further analysis

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes with tests
4. Run tests: `pytest tests/`
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the `LICENSE` file for details.

## 🙏 Acknowledgments

- [Semantic Scholar](https://www.semanticscholar.org/) - Academic paper API
- [Neo4j](https://neo4j.com/) - Graph database platform
- [Ollama](https://ollama.ai/) - Local LLM runtime
- [Groq](https://groq.com/) - Fast LLM inference
- [Anthropic](https://www.anthropic.com/) - Claude AI models

## 📧 Contact

For questions, issues, or feedback:
- Open an issue on GitHub
- Email: akash.sujith@example.com

## 📚 Citation

If you use this framework in your research, please cite:

```bibtex
@software{transitive_citation_semantics,
  author = {Akash Sujith},
  title = {Transitive Citation Semantics: A Framework for Analyzing Semantic Relationship Propagation},
  year = {2026},
  url = {https://github.com/yourusername/transitive-citation-semantics}
}
```

---

**Built with ❤️ for academic research**
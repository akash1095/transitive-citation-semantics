# Scripts

Automation scripts for the Transitive Citation Semantics framework.

## Available Scripts

### 1. `setup_neo4j.sh`

Sets up Neo4j database using Docker Compose.

**Usage:**
```bash
./scripts/setup_neo4j.sh
```

**What it does:**
- Creates Docker network `tcn_network`
- Starts Neo4j container
- Waits for Neo4j to be ready
- Displays connection information

**Access Neo4j:**
- Browser: http://localhost:7474
- Bolt URI: bolt://localhost:7687
- Username: `neo4j`
- Password: `your_password`

---

### 2. `build_simple_graph.py`

Builds a simple 5-layer citation graph from a seed paper.

**Usage:**
```bash
# Set environment variables (optional)
export SEMANTIC_SCHOLAR_API_KEY="your_api_key"
export NEO4J_PASSWORD="your_password"

# Run the script
python scripts/build_simple_graph.py
```

**Configuration:**
- Seed paper: `28692beece311a90f5fa1ca2ec9d0c2ce293d069`
- Max papers per layer: 2
- Citation year filter: 2024
- Reference year filter: 2020
- Layers: L-2 to L+2

**Output:**
- Papers and relationships stored in Neo4j
- Statistics printed to console

---

## Quick Start

### Step 1: Start Neo4j

```bash
./scripts/setup_neo4j.sh
```

### Step 2: Build the Graph

```bash
python scripts/build_simple_graph.py
```

### Step 3: View Results

Open Neo4j Browser: http://localhost:7474

Run Cypher query:
```cypher
// View all papers
MATCH (p:Paper)
RETURN p

// View papers by layer
MATCH (p:Paper)
RETURN p.layer as layer, count(p) as count
ORDER BY layer

// View citation relationships
MATCH (from:Paper)-[r:CITES]->(to:Paper)
RETURN from.title, to.title, r.layer_from, r.layer_to
LIMIT 10
```


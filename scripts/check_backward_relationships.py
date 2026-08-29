"""
Check Backward Relationships in Neo4j

This script checks what backward relationships exist in the databases.
"""

import os
from neo4j import GraphDatabase
from dotenv import load_dotenv
from collections import defaultdict

load_dotenv()

# Database configurations
DB_CONFIGS = {
    "vit": {
        "uri": "bolt://localhost:7688",
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "your_password"),
    },
    "deberta": {
        "uri": "bolt://localhost:7687",
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "your_password"),
    }
}

BACKWARD_TYPES = ["BUILDS_UPON", "ORIGINATES"]

print("="*80)
print("CHECKING BACKWARD RELATIONSHIPS")
print("="*80)

for seed_name in ["vit", "deberta"]:
    print(f"\n{'='*80}")
    print(f"{seed_name.upper()} DATABASE")
    print(f"{'='*80}")
    
    config = DB_CONFIGS[seed_name]
    driver = GraphDatabase.driver(config["uri"], auth=(config["user"], config["password"]))
    
    # Check what layers exist
    with driver.session() as session:
        query = "MATCH (p:Paper) RETURN DISTINCT p.layer as layer ORDER BY layer"
        result = session.run(query)
        layers = [record["layer"] for record in result]
        print(f"\nLayers in database: {layers}")
    
    # Check all relationship types
    with driver.session() as session:
        query = "MATCH ()-[r]->() RETURN DISTINCT type(r) as rel_type"
        result = session.run(query)
        rel_types = [record["rel_type"] for record in result]
        print(f"Relationship types: {rel_types}")
    
    # Count backward relationships
    print(f"\nBackward Relationships:")
    
    # L-1 -> L0 relationships
    if -1 in layers and 0 in layers:
        print(f"\n  L-1 → L0:")
        for rel_type in BACKWARD_TYPES:
            with driver.session() as session:
                query = f"""
                MATCH (l_minus_1:Paper)-[r:{rel_type}]->(l0:Paper)
                WHERE l_minus_1.layer = -1 AND l0.layer = 0
                RETURN count(r) as count
                """
                result = session.run(query)
                count = result.single()["count"]
                print(f"    {rel_type}: {count:,}")
    
    # L-2 -> L-1 relationships
    if -2 in layers and -1 in layers:
        print(f"\n  L-2 → L-1:")
        for rel_type in BACKWARD_TYPES:
            with driver.session() as session:
                query = f"""
                MATCH (l_minus_2:Paper)-[r:{rel_type}]->(l_minus_1:Paper)
                WHERE l_minus_2.layer = -2 AND l_minus_1.layer = -1
                RETURN count(r) as count
                """
                result = session.run(query)
                count = result.single()["count"]
                print(f"    {rel_type}: {count:,}")
    
    # Check total papers per layer
    print(f"\nPapers per layer:")
    for layer in sorted(layers):
        with driver.session() as session:
            query = "MATCH (p:Paper {layer: $layer}) RETURN count(p) as count"
            result = session.run(query, {"layer": layer})
            count = result.single()["count"]
            print(f"  L{layer if layer >= 0 else layer}: {count:,} papers")
    
    driver.close()

print("\n" + "="*80)
print("CHECK COMPLETE")
print("="*80)


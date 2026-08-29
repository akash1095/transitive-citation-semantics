"""
Verify Neo4j Data Extraction

This script directly queries Neo4j databases to verify that the data extracted
by statistical_tests_coherence.py matches the actual database contents.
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

FORWARD_TYPES = ["ADVANCES", "TRANSFERS", "BENCHMARKS", "INVESTIGATES"]

print("="*80)
print("NEO4J DATA VERIFICATION")
print("="*80)

for seed_name in ["vit", "deberta"]:
    print(f"\n{'='*80}")
    print(f"VERIFYING {seed_name.upper()} DATABASE")
    print(f"{'='*80}")
    
    config = DB_CONFIGS[seed_name]
    driver = GraphDatabase.driver(config["uri"], auth=(config["user"], config["password"]))
    
    # Query 1: Count total two-hop paths
    with driver.session() as session:
        query = """
        MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
        WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
        AND type(r1) IN $rel_types AND type(r2) IN $rel_types
        RETURN count(*) as total_paths
        """
        result = session.run(query, {"rel_types": FORWARD_TYPES})
        total_paths = result.single()["total_paths"]
        print(f"\n1. Total Two-Hop Paths: {total_paths:,}")
    
    # Query 2: Count coherent paths (same type at L+1 and L+2)
    with driver.session() as session:
        query = """
        MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
        WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
        AND type(r1) IN $rel_types AND type(r2) IN $rel_types
        AND type(r1) = type(r2)
        RETURN count(*) as coherent_paths
        """
        result = session.run(query, {"rel_types": FORWARD_TYPES})
        coherent_paths = result.single()["coherent_paths"]
        coherence_pct = (coherent_paths / total_paths * 100) if total_paths > 0 else 0
        print(f"2. Coherent Paths: {coherent_paths:,} ({coherence_pct:.2f}%)")
    
    # Query 3: Get transition matrix
    with driver.session() as session:
        query = """
        MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
        WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
        AND type(r1) IN $rel_types AND type(r2) IN $rel_types
        RETURN type(r1) as type_l1, type(r2) as type_l2, count(*) as count
        """
        result = session.run(query, {"rel_types": FORWARD_TYPES})
        
        transition_matrix = defaultdict(lambda: defaultdict(int))
        total_from_db = 0
        
        for record in result:
            type_l1 = record["type_l1"]
            type_l2 = record["type_l2"]
            count = record["count"]
            transition_matrix[type_l1][type_l2] = count
            total_from_db += count
    
    print(f"\n3. Transition Matrix:")
    print(f"   {'From \\ To':<15} {'ADVANCES':<12} {'TRANSFERS':<12} {'BENCHMARKS':<12} {'INVESTIGATES':<12} {'TOTAL':<10}")
    print(f"   {'-'*75}")
    
    grand_total = 0
    diagonal_sum = 0
    
    for from_type in FORWARD_TYPES:
        row_total = sum(transition_matrix[from_type].values())
        grand_total += row_total
        
        # Get diagonal element
        diagonal = transition_matrix[from_type].get(from_type, 0)
        diagonal_sum += diagonal
        
        row_str = f"   {from_type:<15}"
        for to_type in FORWARD_TYPES:
            count = transition_matrix[from_type].get(to_type, 0)
            if from_type == to_type:
                row_str += f" [{count:<10}]"  # Highlight diagonal
            else:
                row_str += f" {count:<12}"
        row_str += f" {row_total:<10}"
        print(row_str)
    
    print(f"   {'-'*75}")
    print(f"   {'TOTAL':<15} {'':<12} {'':<12} {'':<12} {'':<12} {grand_total:<10}")
    print(f"\n   Diagonal sum (coherent): {diagonal_sum:,}")
    
    # Query 4: Verify self-propagation for each type
    print(f"\n4. Self-Propagation Rates:")
    for rel_type in ["ADVANCES", "TRANSFERS", "BENCHMARKS"]:
        with driver.session() as session:
            # Total paths starting with this type
            query_total = """
            MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
            WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
            AND type(r1) = $rel_type AND type(r2) IN $rel_types
            RETURN count(*) as total
            """
            result = session.run(query_total, {"rel_type": rel_type, "rel_types": FORWARD_TYPES})
            total_for_type = result.single()["total"]
            
            # Self-propagating paths
            query_self = """
            MATCH (l0:Paper)-[r1]->(l1:Paper)-[r2]->(l2:Paper)
            WHERE l0.layer = 0 AND l1.layer = 1 AND l2.layer = 2
            AND type(r1) = $rel_type AND type(r2) = $rel_type
            RETURN count(*) as self_prop
            """
            result = session.run(query_self, {"rel_type": rel_type})
            self_prop = result.single()["self_prop"]
            
            rate = (self_prop / total_for_type * 100) if total_for_type > 0 else 0
            print(f"   {rel_type:<15} {self_prop:>6,}/{total_for_type:>6,} = {rate:>6.2f}%")
    
    driver.close()

print("\n" + "="*80)
print("VERIFICATION COMPLETE")
print("="*80)
print("\nCompare these numbers with data/statistical_tests_results.json")
print("All numbers should match exactly.")


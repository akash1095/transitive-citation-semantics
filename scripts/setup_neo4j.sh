#!/bin/bash
# Setup Neo4j using Docker Compose

set -e

echo "=========================================="
echo "Setting up Neo4j for Citation Graph"
echo "=========================================="

# Create network if it doesn't exist
echo "📡 Creating Docker network..."
docker network create tcn_network 2>/dev/null || echo "Network already exists"

# Start Neo4j
echo "🚀 Starting Neo4j container..."
docker-compose -f docker_compose.yaml up -d neo4j

# Wait for Neo4j to be ready
echo "⏳ Waiting for Neo4j to be ready..."
sleep 10

# Check if Neo4j is running
if docker ps | grep -q tcn-neo4j; then
    echo "✅ Neo4j is running!"
    echo ""
    echo "=========================================="
    echo "Neo4j Information:"
    echo "=========================================="
    echo "Browser UI: http://localhost:7474"
    echo "Bolt URI:   bolt://localhost:7687"
    echo "Username:   neo4j"
    echo "Password:   your_password"
    echo "=========================================="
    echo ""
    echo "To view logs: docker logs tcn-neo4j"
    echo "To stop:      docker-compose -f docker_compose.yaml down"
else
    echo "❌ Failed to start Neo4j"
    exit 1
fi


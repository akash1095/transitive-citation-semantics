#!/bin/bash
# Setup script for managing multiple Neo4j databases

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Neo4j Database Setup Manager${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Function to create network if it doesn't exist
create_network() {
    if ! docker network inspect tcn_network >/dev/null 2>&1; then
        echo -e "${YELLOW}Creating Docker network 'tcn_network'...${NC}"
        docker network create tcn_network
        echo -e "${GREEN}✓ Network created${NC}"
    else
        echo -e "${GREEN}✓ Network 'tcn_network' already exists${NC}"
    fi
}

# Function to start DeBERTa database
start_deberta() {
    echo -e "\n${BLUE}Starting DeBERTa Neo4j database...${NC}"
    docker-compose up -d neo4j-deberta neodash-deberta
    echo -e "${GREEN}✓ DeBERTa database started${NC}"
    echo -e "${YELLOW}Browser:${NC} http://localhost:7474"
    echo -e "${YELLOW}Bolt:${NC}    bolt://localhost:7687"
    echo -e "${YELLOW}NeoDash:${NC} http://localhost:5005"
}

# Function to start ViT database
start_vit() {
    echo -e "\n${BLUE}Starting ViT Neo4j database...${NC}"
    docker-compose up -d neo4j-vit neodash-vit
    echo -e "${GREEN}✓ ViT database started${NC}"
    echo -e "${YELLOW}Browser:${NC} http://localhost:7475"
    echo -e "${YELLOW}Bolt:${NC}    bolt://localhost:7688"
    echo -e "${YELLOW}NeoDash:${NC} http://localhost:5006"
}

# Function to start both databases
start_both() {
    echo -e "\n${BLUE}Starting both Neo4j databases...${NC}"
    docker-compose up -d
    echo -e "${GREEN}✓ Both databases started${NC}"
    echo ""
    echo -e "${YELLOW}DeBERTa:${NC}"
    echo -e "  Browser:  http://localhost:7474"
    echo -e "  Bolt:     bolt://localhost:7687"
    echo -e "  NeoDash:  http://localhost:5005"
    echo ""
    echo -e "${YELLOW}ViT:${NC}"
    echo -e "  Browser:  http://localhost:7475"
    echo -e "  Bolt:     bolt://localhost:7688"
    echo -e "  NeoDash:  http://localhost:5006"
}

# Function to stop databases
stop_databases() {
    echo -e "\n${BLUE}Stopping all databases...${NC}"
    docker-compose down
    echo -e "${GREEN}✓ All databases stopped${NC}"
}

# Function to show status
show_status() {
    echo -e "\n${BLUE}Database Status:${NC}"
    docker-compose ps
}

# Main menu
echo "Select an option:"
echo "1) Start DeBERTa database only"
echo "2) Start ViT database only"
echo "3) Start both databases"
echo "4) Stop all databases"
echo "5) Show status"
echo "6) Exit"
echo ""
read -p "Enter choice [1-6]: " choice

create_network

case $choice in
    1)
        start_deberta
        ;;
    2)
        start_vit
        ;;
    3)
        start_both
        ;;
    4)
        stop_databases
        ;;
    5)
        show_status
        ;;
    6)
        echo -e "${GREEN}Exiting...${NC}"
        exit 0
        ;;
    *)
        echo -e "${RED}Invalid choice${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}Done!${NC}"


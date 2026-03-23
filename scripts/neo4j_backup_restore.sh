#!/bin/bash

# Neo4j Backup and Restore Commands
# Usage: ./neo4j_backup_restore.sh [backup|restore] [deberta|vit|test|all]

set -e

COMMAND=$1
DATABASE=$2

backup_deberta() {
    echo "Backing up DeBERTa database..."
    docker run --rm --volumes-from tcn-neo4j-deberta neo4j:latest neo4j-admin database dump neo4j --to-path=/var/lib/neo4j/import
    echo "✓ Backup saved to: ./neo4j-volumes/deberta/import/neo4j.dump"
}

backup_vit() {
    echo "Backing up ViT database..."
    docker run --rm --volumes-from tcn-neo4j-vit neo4j:latest neo4j-admin database dump neo4j --to-path=/var/lib/neo4j/import
    echo "✓ Backup saved to: ./neo4j-volumes/vit/import/neo4j.dump"
}

backup_test() {
    echo "Backing up Test database..."
    docker run --rm --volumes-from tcn-neo4j-test neo4j:latest neo4j-admin database dump neo4j --to-path=/var/lib/neo4j/import
    echo "✓ Backup saved to: ./neo4j-volumes/test/import/neo4j.dump"
}

restore_deberta() {
    echo "Restoring DeBERTa database..."
    docker run --rm -v "$(pwd)/neo4j-volumes/deberta/import/neo4j.dump":/neo4j.dump -v "$(pwd)/neo4j-volumes/deberta/data":/data neo4j:latest bash -c "neo4j-admin database load neo4j --from-path=/neo4j.dump --overwrite-destination=true"
    echo "✓ DeBERTa database restored"
}

restore_vit() {
    echo "Restoring ViT database..."
    docker run --rm -v "$(pwd)/neo4j-volumes/vit/import/neo4j.dump":/neo4j.dump -v "$(pwd)/neo4j-volumes/vit/data":/data neo4j:latest bash -c "neo4j-admin database load neo4j --from-path=/neo4j.dump --overwrite-destination=true"
    echo "✓ ViT database restored"
}

restore_test() {
    echo "Restoring Test database..."
    docker run --rm -v "$(pwd)/neo4j-volumes/test/import/neo4j.dump":/neo4j.dump -v "$(pwd)/neo4j-volumes/test/data":/data neo4j:latest bash -c "neo4j-admin database load neo4j --from-path=/neo4j.dump --overwrite-destination=true"
    echo "✓ Test database restored"
}

# Main logic
if [ "$COMMAND" == "backup" ]; then
    case $DATABASE in
        deberta)
            backup_deberta
            ;;
        vit)
            backup_vit
            ;;
        test)
            backup_test
            ;;
        all)
            backup_deberta
            backup_vit
            backup_test
            ;;
        *)
            echo "Usage: $0 backup [deberta|vit|test|all]"
            exit 1
            ;;
    esac
elif [ "$COMMAND" == "restore" ]; then
    case $DATABASE in
        deberta)
            restore_deberta
            ;;
        vit)
            restore_vit
            ;;
        test)
            restore_test
            ;;
        all)
            restore_deberta
            restore_vit
            restore_test
            ;;
        *)
            echo "Usage: $0 restore [deberta|vit|test|all]"
            exit 1
            ;;
    esac
else
    echo "Usage: $0 [backup|restore] [deberta|vit|test|all]"
    echo ""
    echo "Examples:"
    echo "  $0 backup deberta      # Backup DeBERTa database"
    echo "  $0 backup all          # Backup all databases"
    echo "  $0 restore vit         # Restore ViT database"
    exit 1
fi


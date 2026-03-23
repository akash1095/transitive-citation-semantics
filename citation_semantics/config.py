"""
Configuration Management

Handles loading and managing configuration from YAML files and environment variables.
"""

import sys
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from loguru import logger
from pydantic import Field
from pydantic_settings import BaseSettings

# Default log level


class Config(BaseSettings):
    """Main configuration class for the framework."""

    # Neo4j settings
    neo4j_uri: str = Field(default="bolt://localhost:7687", env="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", env="NEO4J_USER")
    neo4j_password: str = Field(default="", env="NEO4J_PASSWORD")
    neo4j_database: str = Field(default="neo4j", env="NEO4J_DATABASE")

    # Semantic Scholar settings
    semantic_scholar_api_key: Optional[str] = Field(
        default=None, env="SEMANTIC_SCHOLAR_API_KEY"
    )

    # Ollama settings
    ollama_base_url: str = Field(
        default="http://localhost:11434", env="OLLAMA_BASE_URL"
    )
    ollama_model: str = Field(default="llama3.1:8b", env="OLLAMA_MODEL")

    # Groq settings
    groq_api_key: Optional[str] = Field(default=None, env="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.1-8b-instant", env="GROQ_MODEL")

    # Anthropic settings
    anthropic_api_key: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-4.5", env="ANTHROPIC_MODEL")

    # General settings
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    cache_enabled: bool = Field(default=True, env="CACHE_ENABLED")
    cache_dir: str = Field(default="data/cache", env="CACHE_DIR")
    max_workers: int = Field(default=4, env="MAX_WORKERS")
    rate_limit_delay: float = Field(default=1.0, env="RATE_LIMIT_DELAY")

    # Citation graph settings
    backward_layers: int = 2
    forward_layers: int = 2
    max_papers_per_layer: int = 100

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "allow"

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """Load configuration from YAML file."""
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")

        with open(path, "r") as f:
            config_data = yaml.safe_load(f)

        # Flatten nested config
        flat_config = cls._flatten_config(config_data)
        return cls(**flat_config)

    @staticmethod
    def _flatten_config(config: Dict[str, Any], parent_key: str = "") -> Dict[str, Any]:
        """Flatten nested configuration dictionary."""
        items = []
        for k, v in config.items():
            new_key = f"{parent_key}_{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(Config._flatten_config(v, new_key).items())
            else:
                items.append((new_key, v))
        return dict(items)

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key."""
        return getattr(self, key, default)

    def setup_logging(self) -> None:
        """
        Setup logging configuration based on log_level.

        This should be called once at the start of your application.
        """
        # Remove default logger
        logger.remove()

        # Add custom logger with configured level and module information
        logger.add(
            sys.stderr,
            level=self.log_level.upper(),
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | <level>{message}</level>",
        )

        # Suppress debug logs from other libraries
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("neo4j").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)

        logger.info(f"Logging configured at level: {self.log_level.upper()}")

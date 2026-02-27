"""
Helper Utilities

Common utility functions used across the framework.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime
from loguru import logger


def load_json(file_path: str) -> Dict[str, Any]:
    """
    Load JSON file.
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        Parsed JSON data
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    with open(path, "r") as f:
        return json.load(f)


def save_json(data: Any, file_path: str, indent: int = 2) -> None:
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        file_path: Path to save file
        indent: JSON indentation
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, "w") as f:
        json.dump(data, f, indent=indent)
    
    logger.debug(f"Saved JSON to {file_path}")


def format_timestamp(dt: Optional[datetime] = None) -> str:
    """
    Format timestamp for filenames.
    
    Args:
        dt: Datetime object (defaults to now)
        
    Returns:
        Formatted timestamp string
    """
    if dt is None:
        dt = datetime.now()
    return dt.strftime("%Y%m%d_%H%M%S")


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add if truncated
        
    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def batch_items(items: List[Any], batch_size: int) -> List[List[Any]]:
    """
    Split items into batches.
    
    Args:
        items: List of items
        batch_size: Size of each batch
        
    Returns:
        List of batches
    """
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def ensure_dir(path: str) -> Path:
    """
    Ensure directory exists.
    
    Args:
        path: Directory path
        
    Returns:
        Path object
    """
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def parse_paper_id(paper_id: str) -> Dict[str, str]:
    """
    Parse paper ID to determine type (DOI, ArXiv, S2).
    
    Args:
        paper_id: Paper identifier
        
    Returns:
        Dictionary with id_type and normalized_id
    """
    if paper_id.startswith("10."):
        return {"id_type": "doi", "normalized_id": paper_id}
    elif "arxiv" in paper_id.lower() or paper_id.count(".") == 1:
        return {"id_type": "arxiv", "normalized_id": paper_id}
    else:
        return {"id_type": "s2", "normalized_id": paper_id}


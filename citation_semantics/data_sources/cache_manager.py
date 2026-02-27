"""
Cache Manager

Manages local caching of API responses to minimize redundant calls.
"""

import json
import hashlib
from pathlib import Path
from typing import Any, Optional
from datetime import datetime, timedelta

from loguru import logger


class CacheManager:
    """Manages local cache for API responses."""
    
    def __init__(
        self,
        cache_dir: str = "data/cache",
        ttl_days: int = 30,
        enabled: bool = True
    ):
        """
        Initialize cache manager.
        
        Args:
            cache_dir: Directory for cache files
            ttl_days: Time-to-live for cache entries in days
            enabled: Whether caching is enabled
        """
        self.cache_dir = Path(cache_dir)
        self.ttl_days = ttl_days
        self.enabled = enabled
        
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Cache manager initialized at {cache_dir}")
        else:
            logger.info("Cache manager disabled")
    
    def _get_cache_key(self, key: str) -> str:
        """Generate cache key hash."""
        return hashlib.md5(key.encode()).hexdigest()
    
    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for key."""
        cache_key = self._get_cache_key(key)
        return self.cache_dir / f"{cache_key}.json"
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value or None if not found/expired
        """
        if not self.enabled:
            return None
        
        cache_path = self._get_cache_path(key)
        
        if not cache_path.exists():
            return None
        
        try:
            with open(cache_path, "r") as f:
                cache_data = json.load(f)
            
            # Check if expired
            cached_time = datetime.fromisoformat(cache_data["timestamp"])
            if datetime.now() - cached_time > timedelta(days=self.ttl_days):
                logger.debug(f"Cache expired for key: {key}")
                cache_path.unlink()
                return None
            
            logger.debug(f"Cache hit for key: {key}")
            return cache_data["value"]
        
        except Exception as e:
            logger.warning(f"Error reading cache: {e}")
            return None
    
    def set(self, key: str, value: Any) -> None:
        """
        Set value in cache.
        
        Args:
            key: Cache key
            value: Value to cache
        """
        if not self.enabled:
            return
        
        cache_path = self._get_cache_path(key)
        
        try:
            cache_data = {
                "timestamp": datetime.now().isoformat(),
                "key": key,
                "value": value
            }
            
            with open(cache_path, "w") as f:
                json.dump(cache_data, f, indent=2)
            
            logger.debug(f"Cached value for key: {key}")
        
        except Exception as e:
            logger.warning(f"Error writing cache: {e}")
    
    def clear(self) -> None:
        """Clear all cache entries."""
        if not self.enabled:
            return
        
        count = 0
        for cache_file in self.cache_dir.glob("*.json"):
            cache_file.unlink()
            count += 1
        
        logger.info(f"Cleared {count} cache entries")
    
    def get_cache_stats(self) -> dict:
        """Get cache statistics."""
        if not self.enabled:
            return {"enabled": False}
        
        cache_files = list(self.cache_dir.glob("*.json"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            "enabled": True,
            "total_entries": len(cache_files),
            "total_size_mb": total_size / (1024 * 1024),
            "cache_dir": str(self.cache_dir)
        }


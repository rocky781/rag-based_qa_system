"""
Cache management for RAG system.
"""

import os
import json
import hashlib
from typing import Any, Optional
from datetime import datetime, timedelta


class CacheManager:
    """Manage caching for embeddings and results."""
    
    def __init__(self, cache_dir: str = ".cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def _get_cache_path(self, key: str) -> str:
        """Get cache file path for a key."""
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{key_hash}.json")
    
    def get(self, key: str, max_age_hours: int = 24) -> Optional[Any]:
        """
        Get cached value.
        
        Args:
            key: Cache key
            max_age_hours: Maximum age in hours
        
        Returns:
            Cached value or None
        """
        cache_path = self._get_cache_path(key)
        
        if not os.path.exists(cache_path):
            return None
        
        try:
            with open(cache_path, "r") as f:
                data = json.load(f)
            
            cached_at = datetime.fromisoformat(data["timestamp"])
            age = datetime.now() - cached_at
            
            if age > timedelta(hours=max_age_hours):
                return None
            
            return data["value"]
        except (json.JSONDecodeError, KeyError):
            return None
    
    def set(self, key: str, value: Any) -> None:
        """
        Set cached value.
        
        Args:
            key: Cache key
            value: Value to cache
        """
        cache_path = self._get_cache_path(key)
        
        data = {
            "timestamp": datetime.now().isoformat(),
            "value": value
        }
        
        with open(cache_path, "w") as f:
            json.dump(data, f)
    
    def delete(self, key: str) -> None:
        """Delete cached value."""
        cache_path = self._get_cache_path(key)
        
        if os.path.exists(cache_path):
            os.remove(cache_path)
    
    def clear(self) -> None:
        """Clear all cached values."""
        for filename in os.listdir(self.cache_dir):
            if filename.endswith(".json"):
                os.remove(os.path.join(self.cache_dir, filename))
    
    def clear_old(self, max_age_days: int = 7) -> None:
        """Clear old cached values."""
        cutoff = datetime.now() - timedelta(days=max_age_days)
        
        for filename in os.listdir(self.cache_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(self.cache_dir, filename)
                mtime = datetime.fromtimestamp(os.path.getmtime(filepath))
                
                if mtime < cutoff:
                    os.remove(filepath)

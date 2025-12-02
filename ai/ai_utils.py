"""
AI Utilities Module

Helper functions for AI operations including:
- Enhanced caching with Redis support
- Prompt templates
- Response validation
- API call optimization
"""

import os
import json
import hashlib
import time
from typing import Dict, Any, Optional, Callable
from functools import wraps
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

# Try to import Redis for production caching
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logger.warning("Redis not available, using in-memory cache only")


class AICache:
    """
    Intelligent caching system for AI API calls with Redis and in-memory fallback.
    """

    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379, default_ttl: int = 300):
        """
        Initialize cache with Redis if available, otherwise use in-memory.

        Args:
            redis_host: Redis host address
            redis_port: Redis port
            default_ttl: Default TTL in seconds (5 minutes default)
        """
        self.default_ttl = default_ttl
        self.redis_client = None
        self.memory_cache = {}  # Fallback in-memory cache

        if REDIS_AVAILABLE:
            try:
                self.redis_client = redis.Redis(
                    host=redis_host,
                    port=redis_port,
                    decode_responses=True,
                    socket_timeout=5
                )
                # Test connection
                self.redis_client.ping()
                logger.info("Connected to Redis cache")
            except Exception as e:
                logger.warning(f"Redis connection failed: {e}. Using in-memory cache.")
                self.redis_client = None

    def _generate_cache_key(self, prefix: str, data: Dict[str, Any]) -> str:
        """Generate a unique cache key from data."""
        data_str = json.dumps(data, sort_keys=True, default=str)
        hash_key = hashlib.sha256(data_str.encode()).hexdigest()[:16]
        return f"{prefix}:{hash_key}"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Get cached value."""
        if self.redis_client:
            try:
                value = self.redis_client.get(key)
                if value:
                    return json.loads(value)
            except Exception as e:
                logger.warning(f"Redis get failed: {e}")

        # Fallback to memory cache
        if key in self.memory_cache:
            entry = self.memory_cache[key]
            if time.time() < entry["expires_at"]:
                return entry["value"]
            else:
                del self.memory_cache[key]

        return None

    def set(self, key: str, value: Dict[str, Any], ttl: Optional[int] = None):
        """Set cached value with TTL."""
        ttl = ttl or self.default_ttl

        if self.redis_client:
            try:
                self.redis_client.setex(key, ttl, json.dumps(value))
                return
            except Exception as e:
                logger.warning(f"Redis set failed: {e}")

        # Fallback to memory cache
        self.memory_cache[key] = {
            "value": value,
            "expires_at": time.time() + ttl
        }

    def invalidate(self, pattern: str = "*"):
        """Invalidate cache entries matching pattern."""
        if self.redis_client:
            try:
                keys = self.redis_client.keys(pattern)
                if keys:
                    self.redis_client.delete(*keys)
                return
            except Exception as e:
                logger.warning(f"Redis invalidate failed: {e}")

        # Clear memory cache
        if pattern == "*":
            self.memory_cache.clear()
        else:
            # Simple pattern matching for in-memory cache
            keys_to_delete = [k for k in self.memory_cache.keys() if pattern.replace("*", "") in k]
            for key in keys_to_delete:
                del self.memory_cache[key]

    def cache_decorator(self, prefix: str = "ai_cache", ttl: Optional[int] = None):
        """
        Decorator for caching function results.

        Usage:
            @cache.cache_decorator(prefix="insights", ttl=600)
            def get_insights(data):
                ...
        """
        def decorator(func: Callable):
            @wraps(func)
            def wrapper(*args, **kwargs):
                # Generate cache key from arguments
                cache_data = {"args": args, "kwargs": kwargs}
                cache_key = self._generate_cache_key(prefix, cache_data)

                # Try to get from cache
                cached = self.get(cache_key)
                if cached is not None:
                    logger.debug(f"Cache HIT for {func.__name__}")
                    return cached

                # Execute function
                logger.debug(f"Cache MISS for {func.__name__}")
                result = func(*args, **kwargs)

                # Cache result
                self.set(cache_key, result, ttl)

                return result

            return wrapper
        return decorator


# Global cache instance
_global_cache = None


def get_cache(redis_host: str = "localhost", redis_port: int = 6379) -> AICache:
    """Get or create global cache instance."""
    global _global_cache
    if _global_cache is None:
        _global_cache = AICache(redis_host=redis_host, redis_port=redis_port)
    return _global_cache


class PromptTemplates:
    """Collection of reusable prompt templates for AI operations."""

    @staticmethod
    def treasury_insights_prompt(metrics: Dict[str, Any]) -> str:
        """Generate structured prompt for treasury insights."""
        return f"""You are an expert treasury analyst for stablecoin payment routing.

Analyze this transaction data and provide actionable insights:

## Key Metrics
- Transactions: {metrics.get('total_transactions', 0)}
- Volume: ${metrics.get('total_volume', 0):,.2f}
- Avg Cost: {metrics.get('avg_cost_bps', 0):.2f} BPS
- Success Rate: {metrics.get('success_rate', 0):.1f}%

## Trends
{json.dumps(metrics.get('trends', {}), indent=2)}

Provide:
1. Executive summary (2-3 sentences)
2. Key anomalies with severity levels
3. Actionable recommendations with expected impact

Respond in JSON format with keys: summary, anomalies, recommendations."""

    @staticmethod
    def route_optimization_prompt(route_data: Dict[str, Any]) -> str:
        """Generate prompt for route optimization recommendations."""
        return f"""Analyze these payment routes and suggest optimizations:

{json.dumps(route_data, indent=2)}

Consider:
- Cost efficiency (lower BPS is better)
- Settlement speed (lower seconds is better)
- Reliability (higher success rate is better)
- Risk management

Provide specific, quantified recommendations in JSON format."""

    @staticmethod
    def compliance_risk_prompt(checks: Dict[str, Any], amount: float) -> str:
        """Generate prompt for compliance risk analysis."""
        return f"""Analyze compliance risk for ${amount:,.2f} transaction:

{json.dumps(checks, indent=2)}

Provide:
1. Risk assessment (2-3 sentences)
2. Recommended actions
3. Due diligence requirements

Be specific and compliance-focused."""


class ResponseValidator:
    """Validate and sanitize AI responses."""

    @staticmethod
    def validate_insights_response(response: Dict[str, Any]) -> bool:
        """Validate insights response has required structure."""
        required_keys = ["summary", "anomalies", "recommendations"]
        return all(key in response for key in required_keys)

    @staticmethod
    def sanitize_response(response: Any) -> Dict[str, Any]:
        """
        Sanitize AI response, handling various edge cases.

        Args:
            response: Raw AI response

        Returns:
            Sanitized dict with safe values
        """
        if isinstance(response, dict):
            return response

        if isinstance(response, str):
            try:
                # Try to parse as JSON
                parsed = json.loads(response)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

            # Return as summary if can't parse
            return {
                "summary": response,
                "anomalies": [],
                "recommendations": []
            }

        # Fallback
        return {
            "summary": "Unable to parse AI response",
            "anomalies": [],
            "recommendations": [],
            "raw_response": str(response)
        }


class APICallOptimizer:
    """Optimize AI API calls to reduce costs and latency."""

    def __init__(self):
        self.call_history = []
        self.rate_limit_window = 60  # seconds
        self.max_calls_per_window = 60

    def should_throttle(self) -> bool:
        """Check if we should throttle API calls."""
        now = time.time()
        # Remove old entries
        self.call_history = [t for t in self.call_history if now - t < self.rate_limit_window]

        if len(self.call_history) >= self.max_calls_per_window:
            logger.warning("Rate limit approaching, throttling API calls")
            return True

        return False

    def record_call(self):
        """Record an API call."""
        self.call_history.append(time.time())

    def get_call_stats(self) -> Dict[str, Any]:
        """Get API call statistics."""
        now = time.time()
        recent_calls = [t for t in self.call_history if now - t < self.rate_limit_window]

        return {
            "calls_last_minute": len(recent_calls),
            "rate_limit": self.max_calls_per_window,
            "utilization_pct": (len(recent_calls) / self.max_calls_per_window) * 100
        }


# Global optimizer instance
_api_optimizer = APICallOptimizer()


def get_api_optimizer() -> APICallOptimizer:
    """Get global API call optimizer."""
    return _api_optimizer


def batch_ai_calls(items: list, process_func: Callable, batch_size: int = 10) -> list:
    """
    Batch multiple AI calls to optimize API usage.

    Args:
        items: List of items to process
        process_func: Function to process each item
        batch_size: Number of items to process in each batch

    Returns:
        List of results
    """
    results = []
    optimizer = get_api_optimizer()

    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]

        # Check rate limiting
        if optimizer.should_throttle():
            wait_time = 5
            logger.info(f"Throttling: waiting {wait_time}s before next batch")
            time.sleep(wait_time)

        # Process batch
        for item in batch:
            result = process_func(item)
            results.append(result)
            optimizer.record_call()

    return results


if __name__ == "__main__":
    # Test caching
    cache = get_cache()

    test_data = {"key": "value", "timestamp": datetime.now().isoformat()}
    cache.set("test:key", test_data, ttl=60)

    retrieved = cache.get("test:key")
    print(f"Cache test: {retrieved}")

    # Test prompt templates
    metrics = {
        "total_transactions": 100,
        "total_volume": 1500000,
        "avg_cost_bps": 25.5,
        "success_rate": 98.5
    }

    prompt = PromptTemplates.treasury_insights_prompt(metrics)
    print(f"\nGenerated prompt:\n{prompt}")

    # Test API optimizer
    optimizer = get_api_optimizer()
    print(f"\nAPI stats: {optimizer.get_call_stats()}")

"""
Rate Limiting Middleware for Medical Chatbot API
Implements sliding window rate limiting with Redis backend
"""

import time
import asyncio
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta
import json
import redis.asyncio as redis
from collections import defaultdict, deque

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

class RateLimiter:
    """Rate limiter with multiple algorithms"""
    
    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url or settings.redis_url
        self.redis_client = None
        
        # In-memory fallback
        self.memory_store = defaultdict(lambda: deque())
        
        # Rate limit configurations
        self.limits = {
            'default': {
                'requests_per_minute': settings.rate_limit_per_minute,
                'burst_size': settings.rate_limit_burst,
                'window_size': 60  # seconds
            },
            'chat': {
                'requests_per_minute': 30,
                'burst_size': 5,
                'window_size': 60
            },
            'upload': {
                'requests_per_minute': 10,
                'burst_size': 2,
                'window_size': 60
            },
            'admin': {
                'requests_per_minute': 100,
                'burst_size': 10,
                'window_size': 60
            }
        }
    
    async def initialize(self):
        """Initialize Redis connection"""
        try:
            self.redis_client = redis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True
            )
            await self.redis_client.ping()
            logger.info("Rate limiter initialized with Redis backend")
        except Exception as e:
            logger.warning(f"Redis connection failed, using memory backend: {e}")
            self.redis_client = None
    
    def get_client_id(self, request: Request) -> str:
        """Get client identifier for rate limiting"""
        # Try to get user ID from request state (if authenticated)
        if hasattr(request.state, 'user') and request.state.user:
            return f"user:{request.state.user.get('user_id', 'unknown')}"
        
        # Use IP address as fallback
        client_ip = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if not client_ip:
            client_ip = request.headers.get("X-Real-IP", "")
        if not client_ip:
            client_ip = getattr(request.client, 'host', 'unknown')
        
        return f"ip:{client_ip}"
    
    def get_rate_limit_key(self, client_id: str, endpoint_type: str) -> str:
        """Get Redis key for rate limiting"""
        return f"rate_limit:{endpoint_type}:{client_id}"
    
    async def is_allowed(self, request: Request, endpoint_type: str = 'default') -> Tuple[bool, Dict[str, int]]:
        """Check if request is allowed under rate limits"""
        client_id = self.get_client_id(request)
        current_time = int(time.time())
        
        # Get rate limit configuration
        config = self.limits.get(endpoint_type, self.limits['default'])
        window_size = config['window_size']
        max_requests = config['requests_per_minute']
        burst_size = config['burst_size']
        
        if self.redis_client:
            return await self._redis_rate_limit(
                client_id, endpoint_type, current_time, 
                window_size, max_requests, burst_size
            )
        else:
            return await self._memory_rate_limit(
                client_id, endpoint_type, current_time,
                window_size, max_requests, burst_size
            )
    
    async def _redis_rate_limit(
        self, 
        client_id: str, 
        endpoint_type: str,
        current_time: int,
        window_size: int,
        max_requests: int,
        burst_size: int
    ) -> Tuple[bool, Dict[str, int]]:
        """Redis-based sliding window rate limiting"""
        try:
            key = self.get_rate_limit_key(client_id, endpoint_type)
            
            # Use Redis pipeline for atomic operations
            pipe = self.redis_client.pipeline()
            
            # Remove old entries outside the window
            pipe.zremrangebyscore(key, 0, current_time - window_size)
            
            # Count current requests in window
            pipe.zcard(key)
            
            # Add current request
            pipe.zadd(key, {str(current_time): current_time})
            
            # Set expiration
            pipe.expire(key, window_size * 2)
            
            results = await pipe.execute()
            request_count = results[1] + 1  # Include current request
            
            # Check limits
            allowed = request_count <= max_requests
            
            # Calculate remaining and reset time
            remaining = max(0, max_requests - request_count)
            reset_time = current_time + window_size
            
            return allowed, {
                'limit': max_requests,
                'remaining': remaining,
                'reset': reset_time,
                'window': window_size
            }
            
        except Exception as e:
            logger.error(f"Redis rate limiting error: {e}")
            # Fallback to memory-based limiting
            return await self._memory_rate_limit(
                client_id, endpoint_type, current_time,
                window_size, max_requests, burst_size
            )
    
    async def _memory_rate_limit(
        self,
        client_id: str,
        endpoint_type: str, 
        current_time: int,
        window_size: int,
        max_requests: int,
        burst_size: int
    ) -> Tuple[bool, Dict[str, int]]:
        """Memory-based sliding window rate limiting"""
        key = f"{endpoint_type}:{client_id}"
        
        # Clean old requests
        while (self.memory_store[key] and 
               current_time - self.memory_store[key][0] > window_size):
            self.memory_store[key].popleft()
        
        # Check current count
        request_count = len(self.memory_store[key])
        
        # Check if allowed
        allowed = request_count < max_requests
        
        if allowed:
            # Add current request
            self.memory_store[key].append(current_time)
        
        # Calculate remaining and reset
        remaining = max(0, max_requests - request_count - (1 if allowed else 0))
        
        # Estimate reset time (when oldest request expires)
        if self.memory_store[key]:
            reset_time = self.memory_store[key][0] + window_size
        else:
            reset_time = current_time + window_size
        
        return allowed, {
            'limit': max_requests,
            'remaining': remaining,
            'reset': reset_time,
            'window': window_size
        }
    
    async def get_rate_limit_status(self, client_id: str, endpoint_type: str = 'default') -> Dict[str, int]:
        """Get current rate limit status for client"""
        current_time = int(time.time())
        config = self.limits.get(endpoint_type, self.limits['default'])
        
        if self.redis_client:
            try:
                key = self.get_rate_limit_key(client_id, endpoint_type)
                count = await self.redis_client.zcard(key)
                
                return {
                    'limit': config['requests_per_minute'],
                    'remaining': max(0, config['requests_per_minute'] - count),
                    'reset': current_time + config['window_size'],
                    'window': config['window_size']
                }
            except Exception as e:
                logger.error(f"Error getting rate limit status: {e}")
        
        # Fallback to memory store
        key = f"{endpoint_type}:{client_id}"
        count = len(self.memory_store[key])
        
        return {
            'limit': config['requests_per_minute'],
            'remaining': max(0, config['requests_per_minute'] - count),
            'reset': current_time + config['window_size'],
            'window': config['window_size']
        }

# Global rate limiter instance
rate_limiter = RateLimiter()

def setup_rate_limiting(app: FastAPI):
    """Setup rate limiting middleware"""
    
    @app.on_event("startup")
    async def init_rate_limiter():
        await rate_limiter.initialize()
    
    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        """Rate limiting middleware"""
        
        # Skip rate limiting for certain paths
        skip_paths = [
            "/docs",
            "/redoc",
            "/openapi.json",
            "/health/liveness",
            "/health/readiness"
        ]
        
        if any(request.url.path.startswith(path) for path in skip_paths):
            return await call_next(request)
        
        # Determine endpoint type for rate limiting
        endpoint_type = 'default'
        if request.url.path.startswith('/api/v1/chat'):
            endpoint_type = 'chat'
        elif request.url.path.startswith('/api/v1/upload'):
            endpoint_type = 'upload'  
        elif request.url.path.startswith('/api/v1/admin'):
            endpoint_type = 'admin'
        
        # Check rate limit
        try:
            allowed, limit_info = await rate_limiter.is_allowed(request, endpoint_type)
            
            if not allowed:
                # Rate limit exceeded
                logger.warning(f"Rate limit exceeded for {rate_limiter.get_client_id(request)} on {endpoint_type}")
                
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Rate limit exceeded",
                        "detail": f"Too many requests. Limit: {limit_info['limit']} per {limit_info['window']} seconds",
                        "type": "rate_limit_error",
                        "retry_after": limit_info['reset'] - int(time.time())
                    },
                    headers={
                        "X-RateLimit-Limit": str(limit_info['limit']),
                        "X-RateLimit-Remaining": str(limit_info['remaining']),
                        "X-RateLimit-Reset": str(limit_info['reset']),
                        "X-RateLimit-Window": str(limit_info['window']),
                        "Retry-After": str(limit_info['reset'] - int(time.time()))
                    }
                )
            
            # Add rate limit headers to response
            response = await call_next(request)
            
            response.headers["X-RateLimit-Limit"] = str(limit_info['limit'])
            response.headers["X-RateLimit-Remaining"] = str(limit_info['remaining'])
            response.headers["X-RateLimit-Reset"] = str(limit_info['reset'])
            response.headers["X-RateLimit-Window"] = str(limit_info['window'])
            
            return response
            
        except Exception as e:
            logger.error(f"Rate limiting error: {e}")
            # Continue without rate limiting on error
            return await call_next(request)
    
    logger.info("Rate limiting middleware configured")

# Utility functions
async def get_rate_limit_info(request: Request, endpoint_type: str = 'default') -> Dict[str, int]:
    """Get rate limit information for current client"""
    client_id = rate_limiter.get_client_id(request)
    return await rate_limiter.get_rate_limit_status(client_id, endpoint_type)

def configure_rate_limits(new_limits: Dict[str, Dict[str, int]]):
    """Update rate limit configurations"""
    rate_limiter.limits.update(new_limits)
    logger.info(f"Rate limits updated: {new_limits}")

def get_rate_limit_config() -> Dict[str, Dict[str, int]]:
    """Get current rate limit configuration"""
    return rate_limiter.limits.copy()

# Custom rate limiting decorators
def rate_limit(endpoint_type: str = 'default', custom_limit: Optional[int] = None):
    """Decorator for custom rate limiting"""
    def decorator(func):
        async def wrapper(request: Request, *args, **kwargs):
            # Custom rate limiting logic here
            if custom_limit:
                # Implement custom limit checking
                pass
            
            return await func(request, *args, **kwargs)
        return wrapper
    return decorator

# Rate limit bypass for admin/emergency
async def bypass_rate_limit(client_id: str, duration_minutes: int = 10):
    """Temporarily bypass rate limits for a client"""
    try:
        if rate_limiter.redis_client:
            bypass_key = f"rate_limit_bypass:{client_id}"
            expire_time = int(time.time() + (duration_minutes * 60))
            await rate_limiter.redis_client.set(bypass_key, expire_time, ex=duration_minutes * 60)
            logger.info(f"Rate limit bypassed for {client_id} for {duration_minutes} minutes")
            return True
    except Exception as e:
        logger.error(f"Failed to bypass rate limit: {e}")
        return False

async def is_rate_limit_bypassed(client_id: str) -> bool:
    """Check if client has rate limit bypass"""
    try:
        if rate_limiter.redis_client:
            bypass_key = f"rate_limit_bypass:{client_id}"
            result = await rate_limiter.redis_client.get(bypass_key)
            if result:
                expire_time = int(result)
                return int(time.time()) < expire_time
    except Exception as e:
        logger.error(f"Error checking rate limit bypass: {e}")
    
    return False
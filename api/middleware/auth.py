"""
Authentication Middleware for Medical Chatbot API
Handles JWT authentication, API key validation, and user session management
"""

import jwt
import time
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from functools import wraps

from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import JSONResponse

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Security schemes
security = HTTPBearer(auto_error=False)

class AuthenticationError(Exception):
    """Custom authentication error"""
    pass

class JWTManager:
    """JWT token management"""
    
    def __init__(self):
        self.secret_key = settings.secret_key
        self.algorithm = "HS256"
        self.access_token_expire_minutes = settings.access_token_expire_minutes
    
    def create_access_token(self, data: Dict[str, Any], expires_delta: Optional[timedelta] = None) -> str:
        """Create JWT access token"""
        to_encode = data.copy()
        
        if expires_delta:
            expire = datetime.utcnow() + expires_delta
        else:
            expire = datetime.utcnow() + timedelta(minutes=self.access_token_expire_minutes)
        
        to_encode.update({
            "exp": expire,
            "iat": datetime.utcnow(),
            "type": "access_token"
        })
        
        encoded_jwt = jwt.encode(to_encode, self.secret_key, algorithm=self.algorithm)
        return encoded_jwt
    
    def verify_token(self, token: str) -> Dict[str, Any]:
        """Verify and decode JWT token"""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            
            # Check token type
            if payload.get("type") != "access_token":
                raise AuthenticationError("Invalid token type")
            
            # Check expiration
            if payload.get("exp", 0) < time.time():
                raise AuthenticationError("Token expired")
            
            return payload
            
        except jwt.ExpiredSignatureError:
            raise AuthenticationError("Token expired")
        except jwt.InvalidTokenError:
            raise AuthenticationError("Invalid token")
        except Exception as e:
            raise AuthenticationError(f"Token verification failed: {str(e)}")
    
    def create_user_token(self, user_id: str, permissions: list = None) -> str:
        """Create token for a user"""
        return self.create_access_token({
            "sub": user_id,
            "user_id": user_id,
            "permissions": permissions or ["chat:read", "chat:write"],
            "type": "user"
        })
    
    def create_api_key_token(self, api_key_id: str, permissions: list = None) -> str:
        """Create token for API key"""
        return self.create_access_token({
            "sub": api_key_id,
            "api_key_id": api_key_id,
            "permissions": permissions or ["api:basic"],
            "type": "api_key"
        })

# Global JWT manager
jwt_manager = JWTManager()

# Authentication dependencies
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    """Get current authenticated user from JWT token"""
    if not credentials:
        raise HTTPException(
            status_code=401,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    try:
        payload = jwt_manager.verify_token(credentials.credentials)
        
        # Extract user information
        user_info = {
            "user_id": payload.get("user_id"),
            "sub": payload.get("sub"),
            "permissions": payload.get("permissions", []),
            "type": payload.get("type"),
            "exp": payload.get("exp")
        }
        
        return user_info
        
    except AuthenticationError as e:
        raise HTTPException(
            status_code=401,
            detail=str(e),
            headers={"WWW-Authenticate": "Bearer"}
        )

async def get_optional_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Optional[Dict[str, Any]]:
    """Get current user if authenticated, None otherwise"""
    if not credentials:
        return None
    
    try:
        return await get_current_user(credentials)
    except HTTPException:
        return None

def require_permissions(required_permissions: list):
    """Decorator to require specific permissions"""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Get user from kwargs (FastAPI dependency injection)
            user = None
            for key, value in kwargs.items():
                if isinstance(value, dict) and "permissions" in value:
                    user = value
                    break
            
            if not user:
                raise HTTPException(status_code=401, detail="Authentication required")
            
            user_permissions = user.get("permissions", [])
            
            # Check if user has required permissions
            for permission in required_permissions:
                if permission not in user_permissions:
                    raise HTTPException(
                        status_code=403, 
                        detail=f"Permission denied. Required: {permission}"
                    )
            
            return await func(*args, **kwargs)
        return wrapper
    return decorator

def setup_auth_middleware(app: FastAPI):
    """Setup authentication middleware"""
    
    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        """Authentication middleware for all requests"""
        
        # Skip authentication for certain paths
        skip_auth_paths = [
            "/docs",
            "/redoc", 
            "/openapi.json",
            "/health/status",
            "/health/liveness",
            "/health/readiness",
            "/"
        ]
        
        # Check if path should skip authentication
        if any(request.url.path.startswith(path) for path in skip_auth_paths):
            return await call_next(request)
        
        # For development, allow unauthenticated access
        if settings.debug_mode and settings.environment.value == "development":
            return await call_next(request)
        
        # Extract token from Authorization header
        auth_header = request.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={
                    "error": "Authentication required",
                    "detail": "Missing or invalid authorization header",
                    "type": "authentication_error"
                },
                headers={"WWW-Authenticate": "Bearer"}
            )
        
        token = auth_header.split(" ")[1]
        
        try:
            # Verify token
            payload = jwt_manager.verify_token(token)
            
            # Add user info to request state
            request.state.user = payload
            request.state.authenticated = True
            
            logger.debug(f"Authenticated request from user: {payload.get('user_id', 'unknown')}")
            
        except AuthenticationError as e:
            return JSONResponse(
                status_code=401,
                content={
                    "error": "Authentication failed",
                    "detail": str(e),
                    "type": "authentication_error"
                },
                headers={"WWW-Authenticate": "Bearer"}
            )
        except Exception as e:
            logger.error(f"Authentication middleware error: {e}")
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Authentication service error",
                    "detail": "Internal authentication error",
                    "type": "server_error"
                }
            )
        
        response = await call_next(request)
        return response
    
    logger.info("Authentication middleware configured")

# API Key management (simplified for this implementation)
class APIKeyManager:
    """Manage API keys for external access"""
    
    def __init__(self):
        # In production, this would be stored in a database
        self.api_keys = {
            "medical_chatbot_key_1": {
                "name": "Default API Key",
                "permissions": ["chat:read", "chat:write", "upload:read", "upload:write"],
                "created_at": datetime.now(),
                "last_used": None,
                "usage_count": 0
            }
        }
    
    def validate_api_key(self, api_key: str) -> Optional[Dict[str, Any]]:
        """Validate API key and return key info"""
        if api_key in self.api_keys:
            key_info = self.api_keys[api_key].copy()
            key_info["api_key"] = api_key
            
            # Update usage
            self.api_keys[api_key]["last_used"] = datetime.now()
            self.api_keys[api_key]["usage_count"] += 1
            
            return key_info
        return None
    
    def create_api_key(self, name: str, permissions: list) -> str:
        """Create a new API key"""
        import secrets
        api_key = f"medical_chatbot_key_{secrets.token_urlsafe(16)}"
        
        self.api_keys[api_key] = {
            "name": name,
            "permissions": permissions,
            "created_at": datetime.now(),
            "last_used": None,
            "usage_count": 0
        }
        
        return api_key

# Global API key manager
api_key_manager = APIKeyManager()

# Alternative authentication for API keys
async def get_api_key_user(request: Request) -> Optional[Dict[str, Any]]:
    """Get user info from API key"""
    api_key = request.headers.get("X-API-Key")
    if not api_key:
        return None
    
    key_info = api_key_manager.validate_api_key(api_key)
    if key_info:
        return {
            "user_id": f"api_key_{key_info['api_key'][:8]}",
            "type": "api_key",
            "permissions": key_info["permissions"],
            "api_key_name": key_info["name"]
        }
    
    return None

# Combined authentication (JWT or API Key)
async def get_authenticated_user(request: Request, credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    """Get authenticated user from JWT or API key"""
    # Try JWT first
    if credentials:
        try:
            return await get_current_user(credentials)
        except HTTPException:
            pass
    
    # Try API key
    api_user = await get_api_key_user(request)
    if api_user:
        return api_user
    
    # No valid authentication
    raise HTTPException(
        status_code=401,
        detail="Authentication required. Provide either JWT token or API key",
        headers={"WWW-Authenticate": "Bearer"}
    )

# Auth utility functions
def create_user_session(user_id: str, additional_data: Dict[str, Any] = None) -> str:
    """Create a new user session token"""
    data = {"user_id": user_id}
    if additional_data:
        data.update(additional_data)
    
    return jwt_manager.create_user_token(user_id, data.get("permissions"))

def validate_session_token(token: str) -> Dict[str, Any]:
    """Validate session token and return user info"""
    return jwt_manager.verify_token(token)

# Development helpers
def create_dev_token(user_id: str = "dev_user") -> str:
    """Create development token for testing"""
    return jwt_manager.create_user_token(user_id, ["chat:read", "chat:write", "admin:read"])

def get_auth_config() -> Dict[str, Any]:
    """Get current authentication configuration"""
    return {
        "auth_enabled": not (settings.debug_mode and settings.environment.value == "development"),
        "jwt_algorithm": jwt_manager.algorithm,
        "token_expire_minutes": jwt_manager.access_token_expire_minutes,
        "api_keys_enabled": True,
        "total_api_keys": len(api_key_manager.api_keys)
    }
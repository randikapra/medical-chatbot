"""
CORS Middleware Configuration for Medical Chatbot API
Handles Cross-Origin Resource Sharing with security considerations
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

def setup_cors(app: FastAPI):
    """Setup CORS middleware with appropriate security settings"""
    
    # Parse CORS origins from settings
    origins = settings.cors_origins
    
    # Development vs Production CORS settings
    if settings.environment.value == "development":
        # More permissive for development
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
            allow_headers=[
                "Accept",
                "Accept-Language", 
                "Content-Language",
                "Content-Type",
                "Authorization",
                "X-Requested-With",
                "X-Request-ID",
                "X-User-ID",
                "X-Session-ID"
            ],
            expose_headers=[
                "X-Process-Time",
                "X-Request-ID",
                "X-Rate-Limit-Remaining",
                "X-Rate-Limit-Reset"
            ],
            max_age=86400  # 24 hours
        )
        logger.info(f"CORS configured for development with origins: {origins}")
        
    else:
        # More restrictive for production
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            allow_headers=[
                "Accept",
                "Content-Type", 
                "Authorization",
                "X-Requested-With",
                "X-Request-ID",
                "X-User-ID"
            ],
            expose_headers=[
                "X-Process-Time",
                "X-Request-ID"
            ],
            max_age=3600  # 1 hour
        )
        logger.info(f"CORS configured for production with {len(origins)} allowed origins")

def get_cors_config() -> dict:
    """Get current CORS configuration"""
    return {
        "allowed_origins": settings.cors_origins,
        "allow_credentials": True,
        "environment": settings.environment.value,
        "max_age": 86400 if settings.environment.value == "development" else 3600
    }
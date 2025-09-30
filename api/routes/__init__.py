"""
API Routes module for Medical Chatbot
Provides all REST and WebSocket endpoints
"""

from .chat import router as chat_router, websocket_endpoint
from .upload import router as upload_router
from .health import router as health_router
from .admin import router as admin_router

__all__ = [
    'chat_router',
    'upload_router', 
    'health_router',
    'admin_router',
    'websocket_endpoint'
]
# """
# Chat API Routes for Medical Chatbot
# Provides REST and WebSocket endpoints for medical conversations
# """

# import asyncio
# import json
# import logging
# import time
# from typing import Dict, List, Optional, Any
# import uuid
# from datetime import datetime

# from fastapi import APIRouter, HTTPException, Depends, File, UploadFile, WebSocket, WebSocketDisconnect, BackgroundTasks
# from fastapi.security import HTTPBearer
# from pydantic import BaseModel, Field, validator
# from starlette.websockets import WebSocketState

# from config import settings
# from src.core.chatbot import ChatRequest, ChatResponse, MedicalChatbot, Priority
# from src.core.query_processor import QueryType
# from src.core.memory_manager import ConversationContext
# from src.utils.logger import get_logger
# from src.utils.exceptions import ChatbotError
# from src.utils.validators import validate_input, sanitize_input

# logger = get_logger(__name__)

# # Security
# security = HTTPBearer(auto_error=False)

# # Router
# router = APIRouter()

# # Request/Response Models
# class ChatMessage(BaseModel):
#     """Chat message model"""
#     message: str = Field(..., min_length=1, max_length=8000, description="User message")
#     user_id: str = Field(..., min_length=1, max_length=100, description="Unique user identifier")
#     session_id: Optional[str] = Field(None, max_length=100, description="Session identifier")
#     priority: Priority = Field(Priority.NORMAL, description="Message priority")
#     require_sources: bool = Field(True, description="Whether to include sources in response")
#     max_tokens: Optional[int] = Field(None, ge=50, le=4000, description="Maximum response tokens")
#     context_window: int = Field(10, ge=1, le=50, description="Number of previous messages to include")
#     metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
#     @validator('message')
#     def validate_message_content(cls, v):
#         if not validate_input(v):
#             raise ValueError("Invalid message content")
#         return sanitize_input(v)
    
#     @validator('user_id')
#     def validate_user_id(cls, v):
#         if not v.replace('-', '').replace('_', '').isalnum():
#             raise ValueError("Invalid user ID format")
#         return v

# class ImageChatMessage(ChatMessage):
#     """Chat message with image support"""
#     images: Optional[List[str]] = Field(None, max_items=5, description="Base64 encoded images")
#     image_descriptions: Optional[List[str]] = Field(None, description="Optional image descriptions")
    
#     @validator('images')
#     def validate_images(cls, v):
#         if v and not settings.enable_image_processing:
#             raise ValueError("Image processing is disabled")
#         return v

# class ChatResponseModel(BaseModel):
#     """Chat response model"""
#     request_id: str = Field(..., description="Request identifier")
#     response: str = Field(..., description="Chatbot response")
#     sources: List[Dict[str, Any]] = Field(default_factory=list, description="Information sources")
#     confidence: float = Field(..., ge=0, le=1, description="Response confidence score")
#     processing_time: float = Field(..., description="Processing time in seconds")
#     models_used: List[str] = Field(default_factory=list, description="AI models used")
#     metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional response metadata")
#     warnings: List[str] = Field(default_factory=list, description="Any warnings or notices")
#     session_id: str = Field(..., description="Session identifier")
#     timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")

# class ConversationHistoryRequest(BaseModel):
#     """Request model for conversation history"""
#     user_id: str = Field(..., description="User identifier")
#     session_id: Optional[str] = Field(None, description="Specific session ID")
#     limit: int = Field(20, ge=1, le=100, description="Maximum number of messages")

# class ConversationSummaryRequest(BaseModel):
#     """Request model for conversation summary"""
#     user_id: str = Field(..., description="User identifier")
#     session_id: str = Field(..., description="Session identifier")

# # WebSocket Connection Manager
# class ConnectionManager:
#     """Manages WebSocket connections for real-time chat"""
    
#     def __init__(self):
#         self.active_connections: Dict[str, WebSocket] = {}
#         self.user_sessions: Dict[str, str] = {}  # user_id -> session_id
#         self.logger = get_logger(self.__class__.__name__)
    
#     async def connect(self, websocket: WebSocket, user_id: str):
#         """Accept WebSocket connection"""
#         await websocket.accept()
#         connection_id = f"{user_id}_{int(time.time())}"
#         self.active_connections[connection_id] = websocket
#         self.user_sessions[user_id] = connection_id
        
#         self.logger.info(f"WebSocket connected: {connection_id}")
        
#         # Send welcome message
#         await self.send_system_message(
#             connection_id,
#             "Connected to Medical Chatbot. How can I help you today?"
#         )
        
#         return connection_id
    
#     def disconnect(self, connection_id: str):
#         """Remove WebSocket connection"""
#         if connection_id in self.active_connections:
#             del self.active_connections[connection_id]
        
#         # Remove from user sessions
#         for user_id, conn_id in list(self.user_sessions.items()):
#             if conn_id == connection_id:
#                 del self.user_sessions[user_id]
#                 break
        
#         self.logger.info(f"WebSocket disconnected: {connection_id}")
    
#     async def send_message(self, connection_id: str, message: Dict[str, Any]):
#         """Send message to specific connection"""
#         if connection_id in self.active_connections:
#             websocket = self.active_connections[connection_id]
#             try:
#                 await websocket.send_text(json.dumps(message))
#                 return True
#             except Exception as e:
#                 self.logger.error(f"Failed to send message to {connection_id}: {e}")
#                 self.disconnect(connection_id)
#                 return False
#         return False
    
#     async def send_system_message(self, connection_id: str, message: str):
#         """Send system message"""
#         await self.send_message(connection_id, {
#             "type": "system_message",
#             "message": message,
#             "timestamp": datetime.now().isoformat()
#         })
    
#     async def send_chat_response(self, connection_id: str, response: ChatResponse):
#         """Send chat response"""
#         await self.send_message(connection_id, {
#             "type": "chat_response",
#             "response": response.to_dict(),
#             "timestamp": datetime.now().isoformat()
#         })
    
#     async def send_error(self, connection_id: str, error: str):
#         """Send error message"""
#         await self.send_message(connection_id, {
#             "type": "error",
#             "error": error,
#             "timestamp": datetime.now().isoformat()
#         })
    
#     async def send_typing_indicator(self, connection_id: str, is_typing: bool):
#         """Send typing indicator"""
#         await self.send_message(connection_id, {
#             "type": "typing_indicator",
#             "is_typing": is_typing,
#             "timestamp": datetime.now().isoformat()
#         })

# # Global connection manager
# connection_manager = ConnectionManager()

# # Dependency to get chatbot instance
# async def get_chatbot() -> MedicalChatbot:
#     """Get chatbot instance from app state"""
#     from api.main import app
#     chatbot = getattr(app.state, 'chatbot', None)
#     if not chatbot:
#         raise HTTPException(status_code=503, detail="Chatbot not available")
#     return chatbot

# # REST Endpoints
# @router.post("/message", response_model=ChatResponseModel)
# async def send_message(
#     message: ChatMessage,
#     background_tasks: BackgroundTasks,
#     chatbot: MedicalChatbot = Depends(get_chatbot)
# ):
#     """Send a message to the medical chatbot"""
#     try:
#         logger.info(f"Processing chat message from user {message.user_id}")
        
#         # Create chat request
#         chat_request = ChatRequest(
#             user_id=message.user_id,
#             session_id=message.session_id or f"session_{message.user_id}_{int(time.time())}",
#             message=message.message,
#             priority=message.priority,
#             require_sources=message.require_sources,
#             max_response_tokens=message.max_tokens,
#             context_window=message.context_window,
#             metadata=message.metadata
#         )
        
#         # Process with chatbot
#         chat_response = await chatbot.process_chat_request(chat_request)
        
#         # Background task for analytics (if enabled)
#         if settings.enable_caching:  # Using this as analytics flag
#             background_tasks.add_task(
#                 log_interaction,
#                 message.user_id,
#                 chat_request,
#                 chat_response
#             )
        
#         # Convert to API response
#         return ChatResponseModel(
#             request_id=chat_response.request_id,
#             response=chat_response.response,
#             sources=chat_response.sources,
#             confidence=chat_response.confidence,
#             processing_time=chat_response.processing_time,
#             models_used=chat_response.models_used,
#             metadata=chat_response.metadata,
#             warnings=chat_response.warnings,
#             session_id=chat_request.session_id,
#             timestamp=chat_response.timestamp
#         )
        
#     except ChatbotError as e:
#         logger.error(f"Chatbot error: {e}")
#         raise HTTPException(status_code=422, detail=f"Chatbot error: {str(e)}")
#     except Exception as e:
#         logger.error(f"Unexpected error: {e}")
#         raise HTTPException(status_code=500, detail="Internal server error")

# @router.post("/message-with-images", response_model=ChatResponseModel)
# async def send_message_with_images(
#     message: ImageChatMessage,
#     background_tasks: BackgroundTasks,
#     chatbot: MedicalChatbot = Depends(get_chatbot)
# ):
#     """Send a message with images to the medical chatbot"""
#     try:
#         logger.info(f"Processing image message from user {message.user_id}")
        
#         # Process images
#         image_data = []
#         if message.images and settings.enable_image_processing:
#             import base64
#             for img_str in message.images:
#                 try:
#                     # Decode base64 image
#                     img_bytes = base64.b64decode(img_str)
#                     image_data.append(img_bytes)
#                 except Exception as e:
#                     logger.warning(f"Failed to decode image: {e}")
        
#         # Create chat request
#         chat_request = ChatRequest(
#             user_id=message.user_id,
#             session_id=message.session_id or f"session_{message.user_id}_{int(time.time())}",
#             message=message.message,
#             images=image_data,
#             priority=message.priority,
#             require_sources=message.require_sources,
#             max_response_tokens=message.max_tokens,
#             context_window=message.context_window,
#             metadata={
#                 **message.metadata,
#                 'image_descriptions': message.image_descriptions,
#                 'image_count': len(image_data)
#             }
#         )
        
#         # Process with chatbot
#         chat_response = await chatbot.process_chat_request(chat_request)
        
#         # Background task for analytics
#         background_tasks.add_task(log_interaction, message.user_id, chat_request, chat_response)
        
#         # Convert to API response
#         return ChatResponseModel(
#             request_id=chat_response.request_id,
#             response=chat_response.response,
#             sources=chat_response.sources,
#             confidence=chat_response.confidence,
#             processing_time=chat_response.processing_time,
#             models_used=chat_response.models_used,
#             metadata=chat_response.metadata,
#             warnings=chat_response.warnings,
#             session_id=chat_request.session_id,
#             timestamp=chat_response.timestamp
#         )
        
#     except ChatbotError as e:
#         logger.error(f"Chatbot error: {e}")
#         raise HTTPException(status_code=422, detail=f"Chatbot error: {str(e)}")
#     except Exception as e:
#         logger.error(f"Unexpected error: {e}")
#         raise HTTPException(status_code=500, detail="Internal server error")

# @router.post("/conversation/history")
# async def get_conversation_history(
#     request: ConversationHistoryRequest,
#     chatbot: MedicalChatbot = Depends(get_chatbot)
# ):
#     """Get conversation history for a user/session"""
#     try:
#         logger.info(f"Getting conversation history for user {request.user_id}")
        
#         # Get conversation context
#         context = await chatbot.memory_manager.get_conversation_context(
#             session_id=request.session_id or f"session_{request.user_id}",
#             user_id=request.user_id,
#             context_window=request.limit
#         )
        
#         # Format messages
#         messages = []
#         for msg in context.messages[-request.limit:]:
#             messages.append({
#                 'id': msg.id,
#                 'content': msg.content,
#                 'message_type': msg.message_type.value,
#                 'timestamp': msg.timestamp.isoformat(),
#                 'metadata': msg.metadata
#             })
        
#         return {
#             'user_id': request.user_id,
#             'session_id': context.session_id,
#             'messages': messages,
#             'total_interactions': context.total_interactions,
#             'session_start': context.session_start.isoformat(),
#             'last_updated': context.last_updated.isoformat()
#         }
        
#     except Exception as e:
#         logger.error(f"Failed to get conversation history: {e}")
#         raise HTTPException(status_code=500, detail="Failed to retrieve conversation history")

# @router.post("/conversation/summary")
# async def get_conversation_summary(
#     request: ConversationSummaryRequest,
#     chatbot: MedicalChatbot = Depends(get_chatbot)
# ):
#     """Get conversation summary"""
#     try:
#         logger.info(f"Getting conversation summary for session {request.session_id}")
        
#         # Get session summary
#         summary = await chatbot.memory_manager.get_session_summary(
#             request.session_id,
#             request.user_id
#         )
        
#         return summary
        
#     except Exception as e:
#         logger.error(f"Failed to get conversation summary: {e}")
#         raise HTTPException(status_code=500, detail="Failed to retrieve conversation summary")

# @router.delete("/conversation/{session_id}")
# async def delete_conversation(
#     session_id: str,
#     user_id: str,
#     chatbot: MedicalChatbot = Depends(get_chatbot)
# ):
#     """Delete a conversation session"""
#     try:
#         logger.info(f"Deleting conversation session {session_id}")
        
#         success = await chatbot.memory_manager.delete_session(session_id, user_id)
        
#         if success:
#             return {"message": "Conversation deleted successfully", "session_id": session_id}
#         else:
#             raise HTTPException(status_code=404, detail="Conversation not found")
        
#     except Exception as e:
#         logger.error(f"Failed to delete conversation: {e}")
#         raise HTTPException(status_code=500, detail="Failed to delete conversation")

# @router.get("/stats")
# async def get_chat_stats(chatbot: MedicalChatbot = Depends(get_chatbot)):
#     """Get chat statistics"""
#     try:
#         # Get chatbot stats
#         chatbot_stats = chatbot.get_health_status()
        
#         # Get memory stats
#         memory_stats = chatbot.memory_manager.get_memory_usage()
        
#         # Combine stats
#         return {
#             'chatbot_status': chatbot_stats,
#             'memory_usage': memory_stats,
#             'active_connections': len(connection_manager.active_connections),
#             'timestamp': datetime.now().isoformat()
#         }
        
#     except Exception as e:
#         logger.error(f"Failed to get chat stats: {e}")
#         raise HTTPException(status_code=500, detail="Failed to retrieve statistics")

# # WebSocket Endpoint
# async def websocket_endpoint(websocket: WebSocket):
#     """WebSocket endpoint for real-time chat"""
#     connection_id = None
#     user_id = None
    
#     try:
#         # Get user_id from query parameters
#         user_id = websocket.query_params.get('user_id')
#         if not user_id:
#             await websocket.close(code=4000, reason="Missing user_id parameter")
#             return
        
#         # Connect to manager
#         connection_id = await connection_manager.connect(websocket, user_id)
        
#         # Get chatbot instance
#         from api.main import app
#         chatbot = getattr(app.state, 'chatbot', None)
#         if not chatbot:
#             await connection_manager.send_error(connection_id, "Chatbot not available")



"""
FastAPI Main Application for Medical Chatbot
Provides REST and WebSocket APIs with medical-specific endpoints
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Dict, Any, List
import uvicorn

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi

from config import settings, get_configuration_summary, setup_environment
from src.core.chatbot import MedicalChatbot, create_chatbot_instance
from src.vector_db import initialize_vector_system, close_vector_system
from src.utils.logger import get_logger, setup_logging
from src.utils.exceptions import ChatbotError

from .middleware.cors import setup_cors
from .middleware.auth import setup_auth_middleware
from .middleware.rate_limiting import setup_rate_limiting
from .routes.chat import router as chat_router
from .routes.upload import router as upload_router
from .routes.health import router as health_router
from .routes.admin import router as admin_router

# Initialize logger
logger = get_logger(__name__)

# Global chatbot instance
chatbot_instance = None

# """
# FastAPI Main Application for Medical Chatbot
# Provides REST and WebSocket APIs with medical-specific endpoints
# """

# import asyncio
# import logging
# import time
# from contextlib import asynccontextmanager
# from typing import Dict, Any, List
# import uvicorn

# from fastapi import FastAPI, Request, Response
# from fastapi.middleware.cors import CORSMiddleware
# from fastapi.middleware.trustedhost import TrustedHostMiddleware
# from fastapi.responses import JSONResponse, HTMLResponse
# from fastapi.staticfiles import StaticFiles
# from fastapi.openapi.docs import get_swagger_ui_html
# from fastapi.openapi.utils import get_openapi

# from config import settings, get_configuration_summary, setup_environment
# from src.core.chatbot import MedicalChatbot, create_chatbot_instance
# from src.utils.logger import get_logger, setup_logging
# from src.utils.exceptions import ChatbotError

# # Import middleware
# from .middleware import setup_cors, setup_auth_middleware, setup_rate_limiting

# # Import routes  
# from .routes import chat_router, upload_router, health_router, admin_router, websocket_endpoint

# # Initialize logger
# logger = get_logger(__name__)

# # Global chatbot instance and start time
# chatbot_instance = None
start_time = time.time()

# Initialize vector and search systems placeholders
async def initialize_vector_system():
    """Initialize vector database system"""
    try:
        # This would initialize your actual vector system
        logger.info("Vector system initialization placeholder - implement with actual vector DB")
        return True
    except Exception as e:
        logger.error(f"Vector system initialization failed: {e}")
        return False

async def close_vector_system():
    """Close vector database connections"""
    try:
        logger.info("Vector system cleanup placeholder")
    except Exception as e:
        logger.error(f"Vector system cleanup error: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting Medical Chatbot API...")
    
    try:
        # Setup environment and configuration
        if not setup_environment():
            raise RuntimeError("Environment setup failed")
        
        # Initialize vector system
        vector_initialized = await initialize_vector_system()
        if not vector_initialized:
            logger.warning("Vector system initialization failed - some features may be limited")
        
        # Initialize chatbot
        global chatbot_instance
        chatbot_instance = await create_chatbot_instance()
        app.state.chatbot = chatbot_instance
        
        logger.info("Medical Chatbot API started successfully")
        
        yield
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
    
    # Shutdown
    logger.info("Shutting down Medical Chatbot API...")
    
    try:
        # Close chatbot
        if chatbot_instance:
            await chatbot_instance.shutdown()
        
        # Close vector system
        await close_vector_system()
        
        logger.info("Medical Chatbot API shutdown completed")
        
    except Exception as e:
        logger.error(f"Shutdown error: {e}")

# Create FastAPI app
def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    
    app = FastAPI(
        title="Medical Chatbot API",
        description="Advanced Medical AI Chatbot with Multi-LLM Chain and Vector Search",
        version=settings.app_version,
        docs_url="/docs" if settings.debug_mode else None,
        redoc_url="/redoc" if settings.debug_mode else None,
        openapi_url="/openapi.json" if settings.debug_mode else None,
        lifespan=lifespan
    )
    
    # Setup middleware
    setup_middleware(app)
    
    # Include routers
    setup_routes(app)
    
    # Setup exception handlers
    setup_exception_handlers(app)
    
    # Add startup event logging
    @app.on_event("startup")
    async def log_startup():
        config_summary = get_configuration_summary()
        logger.info(f"API Configuration: {config_summary}")
    
    return app

def setup_middleware(app: FastAPI):
    """Setup application middleware"""
    
    # CORS middleware
    setup_cors(app)
    
    # Rate limiting
    setup_rate_limiting(app)
    
    # Authentication (if enabled)
    if not settings.debug_mode:
        setup_auth_middleware(app)
    
    # Trusted host middleware
    if settings.environment.value == "production":
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=["*"]  # Configure this properly in production
        )
    
    # Request logging middleware
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start_time = time.time()
        
        # Log request
        logger.info(f"Request: {request.method} {request.url}")
        
        # Process request
        try:
            response = await call_next(request)
            
            # Log response
            process_time = time.time() - start_time
            logger.info(f"Response: {response.status_code} - {process_time:.3f}s")
            
            # Add processing time header
            response.headers["X-Process-Time"] = str(process_time)
            
            return response
            
        except Exception as e:
            process_time = time.time() - start_time
            logger.error(f"Request failed: {e} - {process_time:.3f}s")
            
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Internal server error",
                    "message": str(e) if settings.debug_mode else "Something went wrong",
                    "type": "server_error"
                }
            )

def setup_routes(app: FastAPI):
    """Setup application routes"""
    
    # API routes
    api_prefix = settings.api_prefix if hasattr(settings, 'api_prefix') else "/api/v1"
    
    app.include_router(
        chat_router,
        prefix=f"{api_prefix}/chat",
        tags=["Chat"]
    )
    
    app.include_router(
        upload_router,
        prefix=f"{api_prefix}/upload",
        tags=["File Upload"]
    )
    
    app.include_router(
        health_router,
        prefix=f"{api_prefix}/health",
        tags=["Health"]
    )
    
    app.include_router(
        admin_router,
        prefix=f"{api_prefix}/admin",
        tags=["Administration"]
    )
    
    # Root endpoints
    @app.get("/", response_class=HTMLResponse)
    async def root():
        """API root endpoint with basic information"""
        return f"""
        <html>
            <head>
                <title>Medical Chatbot API</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    .header {{ color: #2c3e50; }}
                    .info {{ background: #f8f9fa; padding: 20px; border-radius: 8px; }}
                    .endpoint {{ margin: 10px 0; }}
                </style>
            </head>
            <body>
                <h1 class="header">Medical Chatbot API</h1>
                <div class="info">
                    <p><strong>Version:</strong> {settings.app_version}</p>
                    <p><strong>Environment:</strong> {settings.environment.value}</p>
                    <p><strong>Status:</strong> Running</p>
                </div>
                <h2>Available Endpoints:</h2>
                <div class="endpoint">🏥 <a href="{api_prefix}/chat/docs">Chat API</a></div>
                <div class="endpoint">📁 <a href="{api_prefix}/upload/docs">File Upload API</a></div>
                <div class="endpoint">💓 <a href="{api_prefix}/health/status">Health Check</a></div>
                {'<div class="endpoint">📚 <a href="/docs">API Documentation</a></div>' if settings.debug_mode else ''}
                {'<div class="endpoint">🔧 <a href="' + api_prefix + '/admin/dashboard">Admin Dashboard</a></div>' if settings.debug_mode else ''}
            </body>
        </html>
        """
    
    @app.get("/version")
    async def get_version():
        """Get API version information"""
        return {
            "version": settings.app_version,
            "environment": settings.environment.value,
            "debug_mode": settings.debug_mode,
            "features": {
                "web_search": settings.enable_web_search,
                "image_processing": settings.enable_image_processing,
                "memory": settings.enable_memory,
                "model_chaining": settings.enable_model_chaining,
                "caching": settings.enable_caching
            }
        }
    
    # WebSocket endpoint for real-time chat
    from .routes.chat import websocket_endpoint
    app.add_websocket_route("/ws/chat", websocket_endpoint)

def setup_exception_handlers(app: FastAPI):
    """Setup custom exception handlers"""
    
    @app.exception_handler(ChatbotError)
    async def chatbot_exception_handler(request: Request, exc: ChatbotError):
        logger.error(f"Chatbot error: {exc}")
        return JSONResponse(
            status_code=422,
            content={
                "error": "Chatbot error",
                "message": str(exc),
                "type": "chatbot_error"
            }
        )
    
    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError):
        logger.error(f"Value error: {exc}")
        return JSONResponse(
            status_code=400,
            content={
                "error": "Invalid input",
                "message": str(exc),
                "type": "validation_error"
            }
        )
    
    @app.exception_handler(429)
    async def rate_limit_handler(request: Request, exc):
        return JSONResponse(
            status_code=429,
            content={
                "error": "Rate limit exceeded",
                "message": "Too many requests. Please wait before trying again.",
                "type": "rate_limit_error",
                "retry_after": 60
            }
        )
    
    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc):
        return JSONResponse(
            status_code=404,
            content={
                "error": "Not found",
                "message": f"Endpoint {request.url.path} not found",
                "type": "not_found_error"
            }
        )

# Create app instance
app = create_app()

# Custom OpenAPI schema
def custom_openapi():
    """Custom OpenAPI schema with medical-specific documentation"""
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title="Medical Chatbot API",
        version=settings.app_version,
        description="""
        ## Advanced Medical AI Chatbot API
        
        This API provides access to a sophisticated medical chatbot with the following capabilities:
        
        ### 🤖 Core Features
        - **Multi-LLM Chain**: Uses multiple AI models (Local Llama, OpenAI, Gemini, Claude)
        - **Vector Database**: Semantic search through medical literature
        - **Memory Management**: Maintains conversation context
        - **Image Analysis**: Medical image processing capabilities
        - **Web Search**: Falls back to web search for unknown queries
        
        ### 🏥 Medical Specialization
        - Trained on medical literature and guidelines
        - Understands medical terminology and abbreviations
        - Provides appropriate medical disclaimers
        - Sources and cites medical information
        
        ### 🔧 Technical Features
        - Real-time chat via WebSocket
        - File upload for medical documents and images
        - Comprehensive health monitoring
        - Rate limiting and authentication
        - Multi-modal input support
        
        ### ⚠️ Important Notice
        This system is for informational and educational purposes only. 
        Always consult qualified healthcare professionals for medical advice.
        """,
        routes=app.routes,
    )
    
    # Add custom tags
    openapi_schema["tags"] = [
        {
            "name": "Chat",
            "description": "Medical chatbot conversation endpoints"
        },
        {
            "name": "File Upload", 
            "description": "Upload medical documents and images"
        },
        {
            "name": "Health",
            "description": "System health and monitoring endpoints"
        },
        {
            "name": "Administration",
            "description": "Administrative and configuration endpoints"
        }
    ]
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# Development server
def run_dev_server():
    """Run development server with hot reload"""
    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        workers=1 if settings.reload else settings.workers,
        log_level=settings.log_level.value.lower(),
        access_log=True
    )

# Production server  
def run_production_server():
    """Run production server"""
    uvicorn.run(
        "api.main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers,
        log_level=settings.log_level.value.lower(),
        access_log=False,  # Use external access logging in production
        server_header=False,
        date_header=False
    )

if __name__ == "__main__":
    if settings.environment.value == "production":
        run_production_server()
    else:
        run_dev_server()
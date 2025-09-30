"""
Chat API Routes for Medical Chatbot
Provides REST and WebSocket endpoints for medical conversations
"""

import asyncio
import json
import logging
import time
from typing import Dict, List, Optional, Any
import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends, File, UploadFile, WebSocket, WebSocketDisconnect, BackgroundTasks
from fastapi.security import HTTPBearer
from pydantic import BaseModel, Field, validator
from starlette.websockets import WebSocketState

from config import settings
from src.core.chatbot import ChatRequest, ChatResponse, MedicalChatbot, Priority
from src.core.query_processor import QueryType
from src.core.memory_manager import ConversationContext
from src.utils.logger import get_logger
from src.utils.exceptions import ChatbotError
from src.utils.validators import validate_input, sanitize_input

import time
from src.core.chatbot import Priority  # This line was missing the Priority import
# Add these missing imports
from src.data.pdf_processor import PDFProcessor
from src.data.image_processor import ImageProcessor
from src.data.preprocessor import TextPreprocessor
logger = get_logger(__name__)

# Security
security = HTTPBearer(auto_error=False)

# Router
router = APIRouter()

# Request/Response Models
class ChatMessage(BaseModel):
    """Chat message model"""
    message: str = Field(..., min_length=1, max_length=8000, description="User message")
    user_id: str = Field(..., min_length=1, max_length=100, description="Unique user identifier")
    session_id: Optional[str] = Field(None, max_length=100, description="Session identifier")
    priority: Priority = Field(Priority.NORMAL, description="Message priority")
    require_sources: bool = Field(True, description="Whether to include sources in response")
    max_tokens: Optional[int] = Field(None, ge=50, le=4000, description="Maximum response tokens")
    context_window: int = Field(10, ge=1, le=50, description="Number of previous messages to include")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    @validator('message')
    def validate_message_content(cls, v):
        if not validate_input(v):
            raise ValueError("Invalid message content")
        return sanitize_input(v)
    
    @validator('user_id')
    def validate_user_id(cls, v):
        if not v.replace('-', '').replace('_', '').isalnum():
            raise ValueError("Invalid user ID format")
        return v

class ImageChatMessage(ChatMessage):
    """Chat message with image support"""
    images: Optional[List[str]] = Field(None, max_items=5, description="Base64 encoded images")
    image_descriptions: Optional[List[str]] = Field(None, description="Optional image descriptions")
    
    @validator('images')
    def validate_images(cls, v):
        if v and not settings.enable_image_processing:
            raise ValueError("Image processing is disabled")
        return v

class ChatResponseModel(BaseModel):
    """Chat response model"""
    request_id: str = Field(..., description="Request identifier")
    response: str = Field(..., description="Chatbot response")
    sources: List[Dict[str, Any]] = Field(default_factory=list, description="Information sources")
    confidence: float = Field(..., ge=0, le=1, description="Response confidence score")
    processing_time: float = Field(..., description="Processing time in seconds")
    models_used: List[str] = Field(default_factory=list, description="AI models used")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional response metadata")
    warnings: List[str] = Field(default_factory=list, description="Any warnings or notices")
    session_id: str = Field(..., description="Session identifier")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")

class ConversationHistoryRequest(BaseModel):
    """Request model for conversation history"""
    user_id: str = Field(..., description="User identifier")
    session_id: Optional[str] = Field(None, description="Specific session ID")
    limit: int = Field(20, ge=1, le=100, description="Maximum number of messages")

class ConversationSummaryRequest(BaseModel):
    """Request model for conversation summary"""
    user_id: str = Field(..., description="User identifier")
    session_id: str = Field(..., description="Session identifier")

# WebSocket Connection Manager
class ConnectionManager:
    """Manages WebSocket connections for real-time chat"""
    
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.user_sessions: Dict[str, str] = {}  # user_id -> session_id
        self.logger = get_logger(self.__class__.__name__)
    
    async def connect(self, websocket: WebSocket, user_id: str):
        """Accept WebSocket connection"""
        await websocket.accept()
        connection_id = f"{user_id}_{int(time.time())}"
        self.active_connections[connection_id] = websocket
        self.user_sessions[user_id] = connection_id
        
        self.logger.info(f"WebSocket connected: {connection_id}")
        
        # Send welcome message
        await self.send_system_message(
            connection_id,
            "Connected to Medical Chatbot. How can I help you today?"
        )
        
        return connection_id
    
    def disconnect(self, connection_id: str):
        """Remove WebSocket connection"""
        if connection_id in self.active_connections:
            del self.active_connections[connection_id]
        
        # Remove from user sessions
        for user_id, conn_id in list(self.user_sessions.items()):
            if conn_id == connection_id:
                del self.user_sessions[user_id]
                break
        
        self.logger.info(f"WebSocket disconnected: {connection_id}")
    
    async def send_message(self, connection_id: str, message: Dict[str, Any]):
        """Send message to specific connection"""
        if connection_id in self.active_connections:
            websocket = self.active_connections[connection_id]
            try:
                await websocket.send_text(json.dumps(message))
                return True
            except Exception as e:
                self.logger.error(f"Failed to send message to {connection_id}: {e}")
                self.disconnect(connection_id)
                return False
        return False
    
    async def send_system_message(self, connection_id: str, message: str):
        """Send system message"""
        await self.send_message(connection_id, {
            "type": "system_message",
            "message": message,
            "timestamp": datetime.now().isoformat()
        })
    
    async def send_chat_response(self, connection_id: str, response: ChatResponse):
        """Send chat response"""
        await self.send_message(connection_id, {
            "type": "chat_response",
            "response": response.to_dict(),
            "timestamp": datetime.now().isoformat()
        })
    
    async def send_error(self, connection_id: str, error: str):
        """Send error message"""
        await self.send_message(connection_id, {
            "type": "error",
            "error": error,
            "timestamp": datetime.now().isoformat()
        })
    
    async def send_typing_indicator(self, connection_id: str, is_typing: bool):
        """Send typing indicator"""
        await self.send_message(connection_id, {
            "type": "typing_indicator",
            "is_typing": is_typing,
            "timestamp": datetime.now().isoformat()
        })

# Global connection manager
connection_manager = ConnectionManager()

# Dependency to get chatbot instance
async def get_chatbot() -> MedicalChatbot:
    """Get chatbot instance from app state"""
    from api.main import app
    chatbot = getattr(app.state, 'chatbot', None)
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not available")
    return chatbot

# REST Endpoints
@router.post("/message", response_model=ChatResponseModel)
async def send_message(
    message: ChatMessage,
    background_tasks: BackgroundTasks,
    chatbot: MedicalChatbot = Depends(get_chatbot)
):
    """Send a message to the medical chatbot"""
    try:
        logger.info(f"Processing chat message from user {message.user_id}")
        
        # Create chat request
        chat_request = ChatRequest(
            user_id=message.user_id,
            session_id=message.session_id or f"session_{message.user_id}_{int(time.time())}",
            message=message.message,
            priority=message.priority,
            require_sources=message.require_sources,
            max_response_tokens=message.max_tokens,
            context_window=message.context_window,
            metadata=message.metadata
        )
        
        # Process with chatbot
        chat_response = await chatbot.process_chat_request(chat_request)
        
        # Background task for analytics (if enabled)
        if settings.enable_caching:  # Using this as analytics flag
            background_tasks.add_task(
                log_interaction,
                message.user_id,
                chat_request,
                chat_response
            )
        
        # Convert to API response
        return ChatResponseModel(
            request_id=chat_response.request_id,
            response=chat_response.response,
            sources=chat_response.sources,
            confidence=chat_response.confidence,
            processing_time=chat_response.processing_time,
            models_used=chat_response.models_used,
            metadata=chat_response.metadata,
            warnings=chat_response.warnings,
            session_id=chat_request.session_id,
            timestamp=chat_response.timestamp
        )
        
    except ChatbotError as e:
        logger.error(f"Chatbot error: {e}")
        raise HTTPException(status_code=422, detail=f"Chatbot error: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/message-with-images", response_model=ChatResponseModel)
async def send_message_with_images(
    message: ImageChatMessage,
    background_tasks: BackgroundTasks,
    chatbot: MedicalChatbot = Depends(get_chatbot)
):
    """Send a message with images to the medical chatbot"""
    try:
        logger.info(f"Processing image message from user {message.user_id}")
        
        # Process images
        image_data = []
        if message.images and settings.enable_image_processing:
            import base64
            for img_str in message.images:
                try:
                    # Decode base64 image
                    img_bytes = base64.b64decode(img_str)
                    image_data.append(img_bytes)
                except Exception as e:
                    logger.warning(f"Failed to decode image: {e}")
        
        # Create chat request
        chat_request = ChatRequest(
            user_id=message.user_id,
            session_id=message.session_id or f"session_{message.user_id}_{int(time.time())}",
            message=message.message,
            images=image_data,
            priority=message.priority,
            require_sources=message.require_sources,
            max_response_tokens=message.max_tokens,
            context_window=message.context_window,
            metadata={
                **message.metadata,
                'image_descriptions': message.image_descriptions,
                'image_count': len(image_data)
            }
        )
        
        # Process with chatbot
        chat_response = await chatbot.process_chat_request(chat_request)
        
        # Background task for analytics
        background_tasks.add_task(log_interaction, message.user_id, chat_request, chat_response)
        
        # Convert to API response
        return ChatResponseModel(
            request_id=chat_response.request_id,
            response=chat_response.response,
            sources=chat_response.sources,
            confidence=chat_response.confidence,
            processing_time=chat_response.processing_time,
            models_used=chat_response.models_used,
            metadata=chat_response.metadata,
            warnings=chat_response.warnings,
            session_id=chat_request.session_id,
            timestamp=chat_response.timestamp
        )
        
    except ChatbotError as e:
        logger.error(f"Chatbot error: {e}")
        raise HTTPException(status_code=422, detail=f"Chatbot error: {str(e)}")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/conversation/history")
async def get_conversation_history(
    request: ConversationHistoryRequest,
    chatbot: MedicalChatbot = Depends(get_chatbot)
):
    """Get conversation history for a user/session"""
    try:
        logger.info(f"Getting conversation history for user {request.user_id}")
        
        # Get conversation context
        context = await chatbot.memory_manager.get_conversation_context(
            session_id=request.session_id or f"session_{request.user_id}",
            user_id=request.user_id,
            context_window=request.limit
        )
        
        # Format messages
        messages = []
        for msg in context.messages[-request.limit:]:
            messages.append({
                'id': msg.id,
                'content': msg.content,
                'message_type': msg.message_type.value,
                'timestamp': msg.timestamp.isoformat(),
                'metadata': msg.metadata
            })
        
        return {
            'user_id': request.user_id,
            'session_id': context.session_id,
            'messages': messages,
            'total_interactions': context.total_interactions,
            'session_start': context.session_start.isoformat(),
            'last_updated': context.last_updated.isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get conversation history: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve conversation history")

@router.post("/conversation/summary")
async def get_conversation_summary(
    request: ConversationSummaryRequest,
    chatbot: MedicalChatbot = Depends(get_chatbot)
):
    """Get conversation summary"""
    try:
        logger.info(f"Getting conversation summary for session {request.session_id}")
        
        # Get session summary
        summary = await chatbot.memory_manager.get_session_summary(
            request.session_id,
            request.user_id
        )
        
        return summary
        
    except Exception as e:
        logger.error(f"Failed to get conversation summary: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve conversation summary")

@router.delete("/conversation/{session_id}")
async def delete_conversation(
    session_id: str,
    user_id: str,
    chatbot: MedicalChatbot = Depends(get_chatbot)
):
    """Delete a conversation session"""
    try:
        logger.info(f"Deleting conversation session {session_id}")
        
        success = await chatbot.memory_manager.delete_session(session_id, user_id)
        
        if success:
            return {"message": "Conversation deleted successfully", "session_id": session_id}
        else:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
    except Exception as e:
        logger.error(f"Failed to delete conversation: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete conversation")

@router.get("/stats")
async def get_chat_stats(chatbot: MedicalChatbot = Depends(get_chatbot)):
    """Get chat statistics"""
    try:
        # Get chatbot stats
        chatbot_stats = chatbot.get_health_status()
        
        # Get memory stats
        memory_stats = chatbot.memory_manager.get_memory_usage()
        
        # Combine stats
        return {
            'chatbot_status': chatbot_stats,
            'memory_usage': memory_stats,
            'active_connections': len(connection_manager.active_connections),
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get chat stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve statistics")

# WebSocket Endpoint
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time chat"""
    connection_id = None
    user_id = None
    
    try:
        # Get user_id from query parameters
        user_id = websocket.query_params.get('user_id')
        if not user_id:
            await websocket.close(code=4000, reason="Missing user_id parameter")
            return
        
        # Connect to manager
        connection_id = await connection_manager.connect(websocket, user_id)
        
        # Get chatbot instance
        from api.main import app
        chatbot = getattr(app.state, 'chatbot', None)
        if not chatbot:
            await connection_manager.send_error(connection_id, "Chatbot not available")
            return
        
        # Main message loop
        while True:
            try:
                # Receive message
                data = await websocket.receive_text()
                message_data = json.loads(data)
                
                # Validate message
                if 'message' not in message_data:
                    await connection_manager.send_error(connection_id, "Missing message field")
                    continue
                
                # Send typing indicator
                await connection_manager.send_typing_indicator(connection_id, True)
                
                # Create chat request
                chat_request = ChatRequest(
                    user_id=user_id,
                    session_id=message_data.get('session_id', f"ws_session_{user_id}_{int(time.time())}"),
                    message=message_data['message'],
                    priority=Priority(message_data.get('priority', Priority.NORMAL.value)),
                    require_sources=message_data.get('require_sources', True),
                    max_response_tokens=message_data.get('max_tokens'),
                    context_window=message_data.get('context_window', 10),
                    metadata=message_data.get('metadata', {})
                )
                
                # Process with chatbot
                chat_response = await chatbot.process_chat_request(chat_request)
                
                # Stop typing indicator
                await connection_manager.send_typing_indicator(connection_id, False)
                
                # Send response
                await connection_manager.send_chat_response(connection_id, chat_response)
                
                # Log interaction
                await log_interaction(user_id, chat_request, chat_response)
                
            except json.JSONDecodeError:
                await connection_manager.send_error(connection_id, "Invalid JSON format")
            except ChatbotError as e:
                await connection_manager.send_typing_indicator(connection_id, False)
                await connection_manager.send_error(connection_id, f"Chatbot error: {str(e)}")
            except Exception as e:
                await connection_manager.send_typing_indicator(connection_id, False)
                logger.error(f"WebSocket error: {e}")
                await connection_manager.send_error(connection_id, "Internal server error")
    
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {user_id}")
    except Exception as e:
        logger.error(f"WebSocket connection error: {e}")
    finally:
        if connection_id:
            connection_manager.disconnect(connection_id)

# Background tasks
# async def log_interaction(user_id: str, request: ChatRequest, response: ChatResponse):
#     """Log interaction for analytics"""
#     try:
#         interaction_data = {
#             'user_id': user_id,
#             'session_id': request.session_id,
#             'timestamp': datetime.now().isoformat(),
#             'request': request.to_dict(),
#             'response': {
#                 'processing_time': response.processing_time,
#                 'confidence': response.confidence,
#                 'models_used': response.models_used,
#                 'sources_count': len(response.sources),
#                 'word_count': len(response.response.split()),
#                 'error': response.error
#             }
#         }
        
#         # Here you could log to a database, analytics service, etc.
#         logger.info(f"Interaction logged: {interaction_data['timestamp']}")
        
#     except Exception as e:
#         logger.error(f"Failed to log interaction: {e}")

# Background tasks
async def log_interaction(user_id: str, request: ChatRequest, response: ChatResponse):
    """Log interaction for analytics"""
    try:
        interaction_data = {
            'user_id': user_id,
            'session_id': request.session_id,
            'timestamp': datetime.now().isoformat(),
            'request_data': {
                'message_length': len(request.message),
                'priority': request.priority.value,
                'has_images': len(request.images) > 0,
                'context_window': request.context_window
            },
            'response_data': {
                'processing_time': response.processing_time,
                'confidence': response.confidence,
                'models_used': response.models_used,
                'sources_count': len(response.sources),
                'word_count': len(response.response.split()),
                'has_error': response.error is not None
            }
        }
        
        # Here you could log to a database, analytics service, etc.
        logger.info(f"Interaction logged for user {user_id}")
        
    except Exception as e:
        logger.error(f"Failed to log interaction: {e}")

# Health check for chat system
@router.get("/health")
async def chat_health_check(chatbot: MedicalChatbot = Depends(get_chatbot)):
    """Health check for chat system"""
    try:
        health_status = chatbot.get_health_status()
        
        return {
            'status': 'healthy' if health_status['status'] in ['idle', 'processing'] else 'unhealthy',
            'chatbot_status': health_status['status'],
            'uptime': health_status['uptime'],
            'total_requests': health_status['request_count'],
            'error_rate': health_status.get('error_rate', 0),
            'active_websockets': len(connection_manager.active_connections),
            'memory_status': health_status.get('memory_usage', {}),
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Chat health check failed: {e}")
        return {
            'status': 'unhealthy',
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }
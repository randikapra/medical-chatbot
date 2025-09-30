"""
Memory Manager for Medical Chatbot
Handles conversation history, context management, and user session tracking
"""

import asyncio
import json
import logging
import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from enum import Enum
import uuid
import hashlib
import redis
from collections import defaultdict, deque

from config import settings, pinecone_manager, IndexType
from ..utils.logger import get_logger
from ..utils.exceptions import MemoryError

logger = get_logger(__name__)

class MessageType(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"

class SessionStatus(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    EXPIRED = "expired"

@dataclass
class ConversationMessage:
    """Represents a single message in conversation"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = ""
    user_id: str = ""
    message_type: MessageType = MessageType.USER
    content: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    intent: Optional[str] = None
    entities: List[str] = field(default_factory=list)
    confidence: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'id': self.id,
            'session_id': self.session_id,
            'user_id': self.user_id,
            'message_type': self.message_type.value,
            'content': self.content,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata,
            'intent': self.intent,
            'entities': self.entities,
            'confidence': self.confidence
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ConversationMessage':
        """Create from dictionary"""
        return cls(
            id=data.get('id', str(uuid.uuid4())),
            session_id=data.get('session_id', ''),
            user_id=data.get('user_id', ''),
            message_type=MessageType(data.get('message_type', MessageType.USER.value)),
            content=data.get('content', ''),
            timestamp=datetime.fromisoformat(data.get('timestamp', datetime.now().isoformat())),
            metadata=data.get('metadata', {}),
            intent=data.get('intent'),
            entities=data.get('entities', []),
            confidence=data.get('confidence', 1.0)
        )

@dataclass
class ConversationContext:
    """Represents conversation context and history"""
    session_id: str
    user_id: str
    messages: List[ConversationMessage] = field(default_factory=list)
    context_summary: str = ""
    user_profile: Dict[str, Any] = field(default_factory=dict)
    medical_history: List[Dict[str, Any]] = field(default_factory=list)
    current_topics: List[str] = field(default_factory=list)
    last_updated: datetime = field(default_factory=datetime.now)
    session_start: datetime = field(default_factory=datetime.now)
    total_interactions: int = 0
    
    def get_context_summary(self) -> str:
        """Get a summary of the conversation context"""
        if self.context_summary:
            return self.context_summary
        
        if not self.messages:
            return "No conversation history available."
        
        # Generate summary from recent messages
        recent_messages = self.messages[-5:] if len(self.messages) > 5 else self.messages
        summary_parts = []
        
        for msg in recent_messages:
            role = "User" if msg.message_type == MessageType.USER else "Assistant"
            content_preview = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
            summary_parts.append(f"{role}: {content_preview}")
        
        return " | ".join(summary_parts)
    
    def add_message(self, message: ConversationMessage):
        """Add a message to the context"""
        self.messages.append(message)
        self.total_interactions += 1
        self.last_updated = datetime.now()
        
        # Update current topics based on message intent
        if message.intent and message.intent not in self.current_topics:
            self.current_topics.append(message.intent)
            # Keep only last 5 topics
            self.current_topics = self.current_topics[-5:]
    
    def get_recent_messages(self, limit: int = 10) -> List[ConversationMessage]:
        """Get recent messages"""
        return self.messages[-limit:] if len(self.messages) > limit else self.messages
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'session_id': self.session_id,
            'user_id': self.user_id,
            'messages': [msg.to_dict() for msg in self.messages],
            'context_summary': self.context_summary,
            'user_profile': self.user_profile,
            'medical_history': self.medical_history,
            'current_topics': self.current_topics,
            'last_updated': self.last_updated.isoformat(),
            'session_start': self.session_start.isoformat(),
            'total_interactions': self.total_interactions
        }

class MemoryStore:
    """Abstract base class for memory storage"""
    
    async def store_message(self, message: ConversationMessage) -> bool:
        raise NotImplementedError
    
    async def get_messages(self, session_id: str, user_id: str, limit: int = 50) -> List[ConversationMessage]:
        raise NotImplementedError
    
    async def store_context(self, context: ConversationContext) -> bool:
        raise NotImplementedError
    
    async def get_context(self, session_id: str, user_id: str) -> Optional[ConversationContext]:
        raise NotImplementedError
    
    async def delete_session(self, session_id: str, user_id: str) -> bool:
        raise NotImplementedError

class RedisMemoryStore(MemoryStore):
    """Redis-based memory storage"""
    
    def __init__(self):
        self.redis_client = None
        self.connection_pool = None
        self._initialize_redis()
    
    def _initialize_redis(self):
        """Initialize Redis connection"""
        try:
            self.connection_pool = redis.ConnectionPool.from_url(
                settings.redis_url,
                max_connections=20,
                retry_on_timeout=True
            )
            self.redis_client = redis.Redis(connection_pool=self.connection_pool)
            
            # Test connection
            self.redis_client.ping()
            logger.info("Redis memory store initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Redis: {e}")
            self.redis_client = None
    
    async def store_message(self, message: ConversationMessage) -> bool:
        """Store a message in Redis"""
        try:
            if not self.redis_client:
                return False
            
            # Store message
            message_key = f"message:{message.session_id}:{message.id}"
            message_data = json.dumps(message.to_dict(), default=str)
            
            # Store with TTL
            ttl = settings.session_timeout
            self.redis_client.setex(message_key, ttl, message_data)
            
            # Add to session message list
            session_key = f"session_messages:{message.session_id}"
            self.redis_client.lpush(session_key, message.id)
            self.redis_client.expire(session_key, ttl)
            
            # Trim session to max messages
            self.redis_client.ltrim(session_key, 0, settings.conversation_memory_limit - 1)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to store message in Redis: {e}")
            return False
    
    async def get_messages(self, session_id: str, user_id: str, limit: int = 50) -> List[ConversationMessage]:
        """Get messages from Redis"""
        try:
            if not self.redis_client:
                return []
            
            # Get message IDs from session
            session_key = f"session_messages:{session_id}"
            message_ids = self.redis_client.lrange(session_key, 0, limit - 1)
            
            messages = []
            for message_id in message_ids:
                message_key = f"message:{session_id}:{message_id.decode()}"
                message_data = self.redis_client.get(message_key)
                
                if message_data:
                    message_dict = json.loads(message_data.decode())
                    message = ConversationMessage.from_dict(message_dict)
                    
                    # Verify user_id matches
                    if message.user_id == user_id:
                        messages.append(message)
            
            # Sort by timestamp (oldest first)
            messages.sort(key=lambda m: m.timestamp)
            return messages
            
        except Exception as e:
            logger.error(f"Failed to get messages from Redis: {e}")
            return []
    
    async def store_context(self, context: ConversationContext) -> bool:
        """Store conversation context"""
        try:
            if not self.redis_client:
                return False
            
            context_key = f"context:{context.session_id}"
            context_data = json.dumps(context.to_dict(), default=str)
            
            # Store with TTL
            ttl = settings.session_timeout
            self.redis_client.setex(context_key, ttl, context_data)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to store context in Redis: {e}")
            return False
    
    async def get_context(self, session_id: str, user_id: str) -> Optional[ConversationContext]:
        """Get conversation context"""
        try:
            if not self.redis_client:
                return None
            
            context_key = f"context:{session_id}"
            context_data = self.redis_client.get(context_key)
            
            if context_data:
                context_dict = json.loads(context_data.decode())
                
                # Verify user_id matches
                if context_dict.get('user_id') == user_id:
                    # Reconstruct context
                    context = ConversationContext(
                        session_id=context_dict['session_id'],
                        user_id=context_dict['user_id'],
                        context_summary=context_dict.get('context_summary', ''),
                        user_profile=context_dict.get('user_profile', {}),
                        medical_history=context_dict.get('medical_history', []),
                        current_topics=context_dict.get('current_topics', []),
                        last_updated=datetime.fromisoformat(context_dict.get('last_updated', datetime.now().isoformat())),
                        session_start=datetime.fromisoformat(context_dict.get('session_start', datetime.now().isoformat())),
                        total_interactions=context_dict.get('total_interactions', 0)
                    )
                    
                    # Load messages separately
                    context.messages = await self.get_messages(session_id, user_id)
                    
                    return context
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get context from Redis: {e}")
            return None
    
    async def delete_session(self, session_id: str, user_id: str) -> bool:
        """Delete session data"""
        try:
            if not self.redis_client:
                return False
            
            # Get all message IDs for the session
            session_key = f"session_messages:{session_id}"
            message_ids = self.redis_client.lrange(session_key, 0, -1)
            
            # Delete all messages
            for message_id in message_ids:
                message_key = f"message:{session_id}:{message_id.decode()}"
                self.redis_client.delete(message_key)
            
            # Delete session and context keys
            self.redis_client.delete(session_key)
            self.redis_client.delete(f"context:{session_id}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete session from Redis: {e}")
            return False

class InMemoryStore(MemoryStore):
    """In-memory storage for development/testing"""
    
    def __init__(self):
        self.messages: Dict[str, List[ConversationMessage]] = defaultdict(list)
        self.contexts: Dict[str, ConversationContext] = {}
        self.session_timestamps: Dict[str, datetime] = {}
    
    async def store_message(self, message: ConversationMessage) -> bool:
        """Store message in memory"""
        try:
            session_key = f"{message.session_id}:{message.user_id}"
            self.messages[session_key].append(message)
            
            # Limit message history
            if len(self.messages[session_key]) > settings.conversation_memory_limit:
                self.messages[session_key] = self.messages[session_key][-settings.conversation_memory_limit:]
            
            # Update session timestamp
            self.session_timestamps[session_key] = datetime.now()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to store message in memory: {e}")
            return False
    
    async def get_messages(self, session_id: str, user_id: str, limit: int = 50) -> List[ConversationMessage]:
        """Get messages from memory"""
        session_key = f"{session_id}:{user_id}"
        messages = self.messages.get(session_key, [])
        return messages[-limit:] if len(messages) > limit else messages
    
    async def store_context(self, context: ConversationContext) -> bool:
        """Store context in memory"""
        try:
            session_key = f"{context.session_id}:{context.user_id}"
            self.contexts[session_key] = context
            self.session_timestamps[session_key] = datetime.now()
            return True
            
        except Exception as e:
            logger.error(f"Failed to store context in memory: {e}")
            return False
    
    async def get_context(self, session_id: str, user_id: str) -> Optional[ConversationContext]:
        """Get context from memory"""
        session_key = f"{session_id}:{user_id}"
        return self.contexts.get(session_key)
    
    async def delete_session(self, session_id: str, user_id: str) -> bool:
        """Delete session from memory"""
        try:
            session_key = f"{session_id}:{user_id}"
            if session_key in self.messages:
                del self.messages[session_key]
            if session_key in self.contexts:
                del self.contexts[session_key]
            if session_key in self.session_timestamps:
                del self.session_timestamps[session_key]
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete session from memory: {e}")
            return False
    
    def cleanup_expired_sessions(self):
        """Clean up expired sessions"""
        current_time = datetime.now()
        expired_sessions = []
        
        for session_key, timestamp in self.session_timestamps.items():
            if (current_time - timestamp).total_seconds() > settings.session_timeout:
                expired_sessions.append(session_key)
        
        for session_key in expired_sessions:
            if session_key in self.messages:
                del self.messages[session_key]
            if session_key in self.contexts:
                del self.contexts[session_key]
            del self.session_timestamps[session_key]
        
        if expired_sessions:
            logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")

class MemoryManager:
    """Main memory manager for conversation handling"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Initialize storage backend
        if settings.redis_url and settings.redis_url != "redis://localhost:6379":
            self.store = RedisMemoryStore()
        else:
            self.store = InMemoryStore()
            self.logger.warning("Using in-memory storage - data will be lost on restart")
        
        # Memory statistics
        self.stats = {
            'total_messages': 0,
            'total_sessions': 0,
            'active_sessions': 0,
            'memory_usage': 0
        }
        
        # Start background cleanup task
        if isinstance(self.store, InMemoryStore):
            asyncio.create_task(self._periodic_cleanup())
        
        self.logger.info("Memory manager initialized successfully")
    
    async def add_interaction(
        self,
        session_id: str,
        user_id: str,
        user_message: str,
        bot_response: str,
        metadata: Dict[str, Any] = None
    ) -> bool:
        """Add a complete interaction (user message + bot response) to memory"""
        try:
            # Create user message
            user_msg = ConversationMessage(
                session_id=session_id,
                user_id=user_id,
                message_type=MessageType.USER,
                content=user_message,
                metadata=metadata or {}
            )
            
            # Create bot response message
            bot_msg = ConversationMessage(
                session_id=session_id,
                user_id=user_id,
                message_type=MessageType.ASSISTANT,
                content=bot_response,
                metadata=metadata or {}
            )
            
            # Store both messages
            user_stored = await self.store.store_message(user_msg)
            bot_stored = await self.store.store_message(bot_msg)
            
            if user_stored and bot_stored:
                # Update context
                await self._update_context(session_id, user_id, [user_msg, bot_msg])
                self.stats['total_messages'] += 2
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to add interaction: {e}")
            return False
    
    async def add_message(
        self,
        session_id: str,
        user_id: str,
        message: str,
        message_type: MessageType,
        metadata: Dict[str, Any] = None
    ) -> bool:
        """Add a single message to memory"""
        try:
            msg = ConversationMessage(
                session_id=session_id,
                user_id=user_id,
                message_type=message_type,
                content=message,
                metadata=metadata or {}
            )
            
            stored = await self.store.store_message(msg)
            if stored:
                await self._update_context(session_id, user_id, [msg])
                self.stats['total_messages'] += 1
                return True
            
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to add message: {e}")
            return False
    
    async def get_conversation_context(
        self,
        session_id: str,
        user_id: str,
        context_window: int = 10
    ) -> ConversationContext:
        """Get conversation context with specified window"""
        try:
            # Try to get existing context
            context = await self.store.get_context(session_id, user_id)
            
            if context is None:
                # Create new context
                context = ConversationContext(
                    session_id=session_id,
                    user_id=user_id,
                    session_start=datetime.now()
                )
                
                # Load existing messages
                messages = await self.store.get_messages(session_id, user_id, context_window)
                for msg in messages:
                    context.add_message(msg)
            
            # Ensure context has recent messages within window
            if len(context.messages) > context_window:
                context.messages = context.messages[-context_window:]
            
            return context
            
        except Exception as e:
            self.logger.error(f"Failed to get conversation context: {e}")
            # Return minimal context
            return ConversationContext(session_id=session_id, user_id=user_id)
    
    async def _update_context(
        self,
        session_id: str,
        user_id: str,
        new_messages: List[ConversationMessage]
    ):
        """Update conversation context with new messages"""
        try:
            context = await self.store.get_context(session_id, user_id)
            
            if context is None:
                context = ConversationContext(
                    session_id=session_id,
                    user_id=user_id
                )
            
            # Add new messages
            for msg in new_messages:
                context.add_message(msg)
            
            # Generate context summary if needed
            if len(context.messages) >= 10:
                context.context_summary = await self._generate_context_summary(context.messages)
            
            # Store updated context
            await self.store.store_context(context)
            
        except Exception as e:
            self.logger.error(f"Failed to update context: {e}")
    
    async def _generate_context_summary(self, messages: List[ConversationMessage]) -> str:
        """Generate a summary of the conversation"""
        try:
            # Simple summarization - in production, you might use a summarization model
            topics = set()
            user_intents = []
            
            for msg in messages[-10:]:  # Last 10 messages
                if msg.intent:
                    user_intents.append(msg.intent)
                
                # Extract topics from entities
                topics.update(msg.entities)
            
            summary_parts = []
            
            if topics:
                summary_parts.append(f"Discussion topics: {', '.join(list(topics)[:5])}")
            
            if user_intents:
                intent_counts = {}
                for intent in user_intents:
                    intent_counts[intent] = intent_counts.get(intent, 0) + 1
                
                main_intent = max(intent_counts, key=intent_counts.get)
                summary_parts.append(f"Main focus: {main_intent}")
            
            return "; ".join(summary_parts) if summary_parts else "General medical discussion"
            
        except Exception as e:
            self.logger.error(f"Failed to generate context summary: {e}")
            return "Conversation in progress"
    
    async def get_user_profile(self, user_id: str) -> Dict[str, Any]:
        """Get aggregated user profile across sessions"""
        try:
            # This is a placeholder - in production, you might store user profiles separately
            return {
                'user_id': user_id,
                'preferences': {},
                'medical_history': [],
                'interaction_count': 0,
                'last_interaction': None
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get user profile: {e}")
            return {}
    
    async def delete_session(self, session_id: str, user_id: str) -> bool:
        """Delete a conversation session"""
        try:
            return await self.store.delete_session(session_id, user_id)
        except Exception as e:
            self.logger.error(f"Failed to delete session: {e}")
            return False
    
    async def get_session_summary(self, session_id: str, user_id: str) -> Dict[str, Any]:
        """Get session summary statistics"""
        try:
            context = await self.get_conversation_context(session_id, user_id)
            
            return {
                'session_id': session_id,
                'user_id': user_id,
                'message_count': len(context.messages),
                'session_start': context.session_start.isoformat(),
                'last_updated': context.last_updated.isoformat(),
                'total_interactions': context.total_interactions,
                'current_topics': context.current_topics,
                'session_duration': (context.last_updated - context.session_start).total_seconds()
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get session summary: {e}")
            return {}
    
    def get_memory_usage(self) -> Dict[str, Any]:
        """Get memory usage statistics"""
        return {
            'total_messages': self.stats['total_messages'],
            'total_sessions': self.stats['total_sessions'],
            'active_sessions': self.stats['active_sessions'],
            'store_type': type(self.store).__name__
        }
    
    async def _periodic_cleanup(self):
        """Periodic cleanup task for in-memory storage"""
        while True:
            try:
                if isinstance(self.store, InMemoryStore):
                    self.store.cleanup_expired_sessions()
                
                await asyncio.sleep(300)  # Run every 5 minutes
                
            except Exception as e:
                self.logger.error(f"Cleanup task error: {e}")
                await asyncio.sleep(60)  # Retry after 1 minute
    
    async def flush(self):
        """Flush any pending operations"""
        try:
            # For Redis, this might involve ensuring all operations are complete
            # For in-memory, this is a no-op
            self.logger.info("Memory manager flushed successfully")
        except Exception as e:
            self.logger.error(f"Failed to flush memory manager: {e}")

# Utility functions
async def create_memory_manager() -> MemoryManager:
    """Create and initialize memory manager"""
    return MemoryManager()

def create_conversation_message(
    session_id: str,
    user_id: str,
    content: str,
    message_type: MessageType,
    metadata: Dict[str, Any] = None
) -> ConversationMessage:
    """Create a conversation message"""
    return ConversationMessage(
        session_id=session_id,
        user_id=user_id,
        content=content,
        message_type=message_type,
        metadata=metadata or {}
    )

if __name__ == "__main__":
    # Test memory manager
    async def test_memory():
        memory = MemoryManager()
        
        # Test adding interaction
        success = await memory.add_interaction(
            session_id="test_session",
            user_id="test_user",
            user_message="What are the symptoms of diabetes?",
            bot_response="Common symptoms include increased thirst, frequent urination, and fatigue.",
            metadata={'confidence': 0.9}
        )
        
        print(f"Interaction added: {success}")
        
        # Test getting context
        context = await memory.get_conversation_context("test_session", "test_user")
        print(f"Context messages: {len(context.messages)}")
        print(f"Context summary: {context.get_context_summary()}")
    
    # Run test
    # asyncio.run(test_memory())
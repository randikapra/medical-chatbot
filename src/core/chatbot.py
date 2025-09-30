"""
Main Chatbot Orchestrator for Medical Chatbot
Handles multi-question processing, model chaining, memory management, and response coordination
"""

import asyncio
import logging
import time
import uuid
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime
import traceback

from config import (
    settings, model_config_manager, pinecone_manager, api_config_manager,
    TaskType, ModelType, get_model_config, get_chain_config
)

from .memory_manager import MemoryManager, ConversationContext
from .query_processor import QueryProcessor, QueryType, ParsedQuery
from .response_formatter import ResponseFormatter, FormattedResponse
from ..models.model_chain import ModelChain, ChainResponse
from ..vector_db.retrieval import VectorRetrieval
from ..search.search_router import SearchRouter
from ..utils.logger import get_logger
from ..utils.exceptions import ChatbotError, ModelError, RetrievalError
from ..utils.validators import validate_input, sanitize_input

logger = get_logger(__name__)

class ChatbotState(str, Enum):
    IDLE = "idle"
    PROCESSING = "processing"
    RETRIEVING = "retrieving"
    GENERATING = "generating"
    ERROR = "error"
    MAINTENANCE = "maintenance"

class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    EMERGENCY = "emergency"

@dataclass
class ChatRequest:
    """Represents a chat request with metadata"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    session_id: str = ""
    message: str = ""
    images: List[bytes] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    priority: Priority = Priority.NORMAL
    timestamp: datetime = field(default_factory=datetime.now)
    require_sources: bool = True
    max_response_tokens: Optional[int] = None
    preferred_models: List[str] = field(default_factory=list)
    context_window: int = 10  # Number of previous messages to include
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert request to dictionary"""
        return {
            'id': self.id,
            'user_id': self.user_id,
            'session_id': self.session_id,
            'message': self.message,
            'metadata': self.metadata,
            'priority': self.priority.value,
            'timestamp': self.timestamp.isoformat(),
            'require_sources': self.require_sources,
            'max_response_tokens': self.max_response_tokens,
            'preferred_models': self.preferred_models,
            'context_window': self.context_window,
            'has_images': len(self.images) > 0
        }

@dataclass
class ChatResponse:
    """Represents a chat response with metadata"""
    request_id: str
    response: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    processing_time: float = 0.0
    models_used: List[str] = field(default_factory=list)
    retrieved_chunks: List[Dict[str, Any]] = field(default_factory=list)
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert response to dictionary"""
        return {
            'request_id': self.request_id,
            'response': self.response,
            'sources': self.sources,
            'confidence': self.confidence,
            'processing_time': self.processing_time,
            'models_used': self.models_used,
            'retrieved_chunks': len(self.retrieved_chunks),
            'search_results': len(self.search_results),
            'metadata': self.metadata,
            'timestamp': self.timestamp.isoformat(),
            'error': self.error,
            'warnings': self.warnings
        }

class MedicalChatbot:
    """Main Medical Chatbot Orchestrator"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.state = ChatbotState.IDLE
        self.start_time = datetime.now()
        
        # Initialize core components
        self._initialize_components()
        
        # Performance tracking
        self.request_count = 0
        self.error_count = 0
        self.average_response_time = 0.0
        
        # Rate limiting
        self.request_history = []
        self.max_requests_per_minute = settings.rate_limit_per_minute
        
        self.logger.info("Medical Chatbot initialized successfully")
    
    def _initialize_components(self):
        """Initialize all chatbot components"""
        try:
            self.logger.info("Initializing chatbot components...")
            
            # Core processing components
            self.memory_manager = MemoryManager()
            self.query_processor = QueryProcessor()
            self.response_formatter = ResponseFormatter()
            
            # Model and retrieval components
            self.model_chain = ModelChain()
            self.vector_retrieval = VectorRetrieval()
            self.search_router = SearchRouter()
            
            # Component status
            self.components_status = {
                'memory_manager': True,
                'query_processor': True,
                'response_formatter': True,
                'model_chain': True,
                'vector_retrieval': True,
                'search_router': True
            }
            
            self.logger.info("All components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize components: {e}")
            self.state = ChatbotState.ERROR
            raise ChatbotError(f"Component initialization failed: {e}")
    
    async def process_chat_request(self, request: ChatRequest) -> ChatResponse:
        """
        Main method to process a chat request
        Handles multi-question parsing, knowledge retrieval, model chaining, and response formatting
        """
        start_time = time.time()
        self.state = ChatbotState.PROCESSING
        
        try:
            self.logger.info(f"Processing chat request: {request.id}")
            
            # Rate limiting check
            if not self._check_rate_limit(request.user_id):
                raise ChatbotError("Rate limit exceeded")
            
            # Input validation and sanitization
            validated_request = await self._validate_and_sanitize_request(request)
            
            # Load conversation context
            context = await self._load_conversation_context(validated_request)
            
            # Parse and process queries
            parsed_queries = await self._parse_queries(validated_request, context)
            
            # Process each query
            query_responses = []
            for query in parsed_queries:
                query_response = await self._process_single_query(query, context, validated_request)
                query_responses.append(query_response)
            
            # Combine and format responses
            final_response = await self._combine_responses(query_responses, validated_request)
            
            # Update memory
            await self._update_memory(validated_request, final_response, context)
            
            # Update performance metrics
            processing_time = time.time() - start_time
            self._update_metrics(processing_time, success=True)
            
            final_response.processing_time = processing_time
            self.state = ChatbotState.IDLE
            
            self.logger.info(f"Successfully processed request {request.id} in {processing_time:.2f}s")
            return final_response
            
        except Exception as e:
            processing_time = time.time() - start_time
            self._update_metrics(processing_time, success=False)
            self.state = ChatbotState.ERROR
            
            error_response = ChatResponse(
                request_id=request.id,
                response="I apologize, but I encountered an error while processing your request. Please try again.",
                error=str(e),
                processing_time=processing_time,
                metadata={'error_type': type(e).__name__}
            )
            
            self.logger.error(f"Error processing request {request.id}: {e}")
            return error_response
    
    async def _validate_and_sanitize_request(self, request: ChatRequest) -> ChatRequest:
        """Validate and sanitize the incoming request"""
        try:
            # Input validation
            if not validate_input(request.message):
                raise ChatbotError("Invalid input message")
            
            # Sanitize input
            sanitized_message = sanitize_input(request.message)
            request.message = sanitized_message
            
            # Validate message length
            if len(request.message) > settings.max_tokens_per_request:
                request.message = request.message[:settings.max_tokens_per_request]
                self.logger.warning(f"Message truncated for request {request.id}")
            
            # Validate images if present
            if request.images and not settings.enable_image_processing:
                request.images = []
                self.logger.warning("Image processing disabled, ignoring images")
            
            # Set defaults
            if not request.session_id:
                request.session_id = f"session_{request.user_id}_{int(time.time())}"
            
            return request
            
        except Exception as e:
            raise ChatbotError(f"Request validation failed: {e}")
    
    async def _load_conversation_context(self, request: ChatRequest) -> ConversationContext:
        """Load conversation context from memory"""
        try:
            if not settings.enable_memory:
                return ConversationContext(
                    session_id=request.session_id,
                    user_id=request.user_id,
                    messages=[],
                    context_summary=""
                )
            
            context = await self.memory_manager.get_conversation_context(
                session_id=request.session_id,
                user_id=request.user_id,
                context_window=request.context_window
            )
            
            return context
            
        except Exception as e:
            self.logger.error(f"Failed to load conversation context: {e}")
            # Return empty context as fallback
            return ConversationContext(
                session_id=request.session_id,
                user_id=request.user_id,
                messages=[],
                context_summary=""
            )
    
    async def _parse_queries(self, request: ChatRequest, context: ConversationContext) -> List[ParsedQuery]:
        """Parse the user message into individual queries"""
        try:
            self.logger.debug(f"Parsing queries for request {request.id}")
            
            parsed_queries = await self.query_processor.parse_message(
                message=request.message,
                context=context,
                images=request.images
            )
            
            self.logger.info(f"Parsed {len(parsed_queries)} queries from request {request.id}")
            return parsed_queries
            
        except Exception as e:
            self.logger.error(f"Query parsing failed: {e}")
            # Fallback: treat entire message as single query
            fallback_query = ParsedQuery(
                id=str(uuid.uuid4()),
                text=request.message,
                query_type=QueryType.GENERAL_QUESTION,
                intent="general_medical_query",
                entities=[],
                priority=request.priority.value,
                requires_search=True
            )
            return [fallback_query]
    
    async def _process_single_query(
        self, 
        query: ParsedQuery, 
        context: ConversationContext, 
        request: ChatRequest
    ) -> Dict[str, Any]:
        """Process a single parsed query"""
        try:
            self.logger.debug(f"Processing query: {query.id}")
            
            # Determine processing strategy based on query type
            strategy = self._get_processing_strategy(query)
            
            # Retrieve relevant knowledge
            retrieved_knowledge = await self._retrieve_knowledge(query, context)
            
            # Check if web search is needed
            if self._should_perform_web_search(query, retrieved_knowledge):
                search_results = await self._perform_web_search(query)
                retrieved_knowledge['web_search'] = search_results
            
            # Generate response using model chain
            model_response = await self._generate_response(
                query=query,
                context=context,
                knowledge=retrieved_knowledge,
                strategy=strategy,
                request=request
            )
            
            return {
                'query': query,
                'knowledge': retrieved_knowledge,
                'model_response': model_response,
                'strategy': strategy
            }
            
        except Exception as e:
            self.logger.error(f"Failed to process query {query.id}: {e}")
            return {
                'query': query,
                'knowledge': {},
                'model_response': ChainResponse(
                    response=f"I encountered an error processing this part of your question: {str(e)}",
                    confidence=0.0,
                    models_used=[],
                    metadata={'error': str(e)}
                ),
                'strategy': 'error_fallback'
            }
    
    def _get_processing_strategy(self, query: ParsedQuery) -> str:
        """Determine the best processing strategy for a query"""
        if query.query_type == QueryType.MEDICAL_DIAGNOSIS:
            return "medical_diagnosis_chain"
        elif query.query_type == QueryType.DRUG_INFORMATION:
            return "drug_information_chain"
        elif query.query_type == QueryType.EMERGENCY:
            return "emergency_triage_chain"
        elif query.query_type == QueryType.IMAGE_ANALYSIS:
            return "image_analysis_chain"
        else:
            return "general_qa_chain"
    
    async def _retrieve_knowledge(self, query: ParsedQuery, context: ConversationContext) -> Dict[str, Any]:
        """Retrieve relevant knowledge from vector database"""
        try:
            self.state = ChatbotState.RETRIEVING
            
            knowledge = {}
            
            # Vector database retrieval
            if settings.enable_caching:
                vector_results = await self.vector_retrieval.retrieve_with_cache(
                    query=query.text,
                    query_type=query.query_type,
                    top_k=15,
                    context=context
                )
            else:
                vector_results = await self.vector_retrieval.retrieve(
                    query=query.text,
                    query_type=query.query_type,
                    top_k=15,
                    context=context
                )
            
            knowledge['vector_results'] = vector_results
            
            # Image analysis if applicable
            if query.images and settings.enable_image_processing:
                image_analysis = await self._analyze_images(query.images)
                knowledge['image_analysis'] = image_analysis
            
            return knowledge
            
        except Exception as e:
            self.logger.error(f"Knowledge retrieval failed: {e}")
            return {}
    
    def _should_perform_web_search(self, query: ParsedQuery, knowledge: Dict[str, Any]) -> bool:
        """Determine if web search is needed"""
        if not settings.enable_web_search:
            return False
        
        # Check if we have sufficient knowledge from vector DB
        vector_results = knowledge.get('vector_results', [])
        if not vector_results:
            return True
        
        # Check confidence of retrieved results
        avg_confidence = sum(r.get('score', 0) for r in vector_results) / len(vector_results)
        if avg_confidence < 0.7:
            return True
        
        # Always search for emergency queries
        if query.query_type == QueryType.EMERGENCY:
            return True
        
        # Search for recent drug/treatment information
        if query.query_type in [QueryType.DRUG_INFORMATION, QueryType.TREATMENT]:
            return True
        
        return False
    
    async def _perform_web_search(self, query: ParsedQuery) -> List[Dict[str, Any]]:
        """Perform web search for additional information"""
        try:
            search_results = await self.search_router.search(
                query=query.text,
                query_type=query.query_type.value,
                max_results=10
            )
            
            self.logger.info(f"Web search returned {len(search_results)} results for query {query.id}")
            return search_results
            
        except Exception as e:
            self.logger.error(f"Web search failed: {e}")
            return []
    
    async def _analyze_images(self, images: List[bytes]) -> Dict[str, Any]:
        """Analyze medical images"""
        try:
            # This would integrate with vision models
            # For now, return placeholder
            return {
                'image_count': len(images),
                'analysis': 'Image analysis functionality will be implemented with vision models',
                'findings': []
            }
        except Exception as e:
            self.logger.error(f"Image analysis failed: {e}")
            return {}
    
    async def _generate_response(
        self,
        query: ParsedQuery,
        context: ConversationContext,
        knowledge: Dict[str, Any],
        strategy: str,
        request: ChatRequest
    ) -> ChainResponse:
        """Generate response using model chain"""
        try:
            self.state = ChatbotState.GENERATING
            
            # Select appropriate chain configuration
            chain_config = get_chain_config(strategy.replace('_chain', ''))
            if not chain_config:
                chain_config = get_chain_config('general_qa')
            
            # Prepare input for model chain
            chain_input = {
                'query': query.text,
                'query_type': query.query_type.value,
                'context': context.get_context_summary(),
                'knowledge': knowledge,
                'conversation_history': [msg.to_dict() for msg in context.messages[-5:]],  # Last 5 messages
                'user_preferences': request.metadata.get('preferences', {}),
                'max_tokens': request.max_response_tokens or settings.max_tokens_per_request
            }
            
            # Generate response
            response = await self.model_chain.process(
                input_data=chain_input,
                chain_config=chain_config,
                preferred_models=request.preferred_models
            )
            
            return response
            
        except Exception as e:
            self.logger.error(f"Response generation failed: {e}")
            return ChainResponse(
                response="I apologize, but I'm unable to generate a proper response at the moment. Please try rephrasing your question.",
                confidence=0.0,
                models_used=[],
                metadata={'error': str(e)}
            )
    
    async def _combine_responses(self, query_responses: List[Dict[str, Any]], request: ChatRequest) -> ChatResponse:
        """Combine multiple query responses into final response"""
        try:
            if len(query_responses) == 1:
                # Single query - format directly
                query_response = query_responses[0]
                return await self._format_single_response(query_response, request)
            
            # Multiple queries - combine responses
            combined_response = await self._format_multi_response(query_responses, request)
            return combined_response
            
        except Exception as e:
            self.logger.error(f"Response combination failed: {e}")
            return ChatResponse(
                request_id=request.id,
                response="I encountered an error combining the responses. Please try again.",
                error=str(e)
            )
    
    async def _format_single_response(self, query_response: Dict[str, Any], request: ChatRequest) -> ChatResponse:
        """Format a single query response"""
        query = query_response['query']
        model_response = query_response['model_response']
        knowledge = query_response['knowledge']
        
        # Format with sources and citations
        formatted_response = await self.response_formatter.format_response(
            response=model_response.response,
            sources=self._extract_sources(knowledge),
            query_type=query.query_type,
            require_sources=request.require_sources
        )
        
        return ChatResponse(
            request_id=request.id,
            response=formatted_response.formatted_text,
            sources=formatted_response.sources,
            confidence=model_response.confidence,
            models_used=model_response.models_used,
            retrieved_chunks=knowledge.get('vector_results', []),
            search_results=knowledge.get('web_search', []),
            metadata={
                'query_type': query.query_type.value,
                'strategy': query_response['strategy'],
                'model_metadata': model_response.metadata
            }
        )
    
    async def _format_multi_response(self, query_responses: List[Dict[str, Any]], request: ChatRequest) -> ChatResponse:
        """Format multiple query responses"""
        combined_text = []
        all_sources = []
        all_models = set()
        all_chunks = []
        all_search_results = []
        total_confidence = 0.0
        
        for i, query_response in enumerate(query_responses, 1):
            query = query_response['query']
            model_response = query_response['model_response']
            knowledge = query_response['knowledge']
            
            # Format individual response
            formatted = await self.response_formatter.format_response(
                response=model_response.response,
                sources=self._extract_sources(knowledge),
                query_type=query.query_type,
                require_sources=request.require_sources,
                section_number=i if len(query_responses) > 1 else None
            )
            
            combined_text.append(formatted.formatted_text)
            all_sources.extend(formatted.sources)
            all_models.update(model_response.models_used)
            all_chunks.extend(knowledge.get('vector_results', []))
            all_search_results.extend(knowledge.get('web_search', []))
            total_confidence += model_response.confidence
        
        # Combine all responses
        final_response_text = "\n\n".join(combined_text)
        average_confidence = total_confidence / len(query_responses) if query_responses else 0.0
        
        return ChatResponse(
            request_id=request.id,
            response=final_response_text,
            sources=all_sources,
            confidence=average_confidence,
            models_used=list(all_models),
            retrieved_chunks=all_chunks,
            search_results=all_search_results,
            metadata={
                'multi_query': True,
                'query_count': len(query_responses),
                'strategies': [qr['strategy'] for qr in query_responses]
            }
        )
    
    def _extract_sources(self, knowledge: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract and format sources from knowledge"""
        sources = []
        
        # Vector database sources
        for result in knowledge.get('vector_results', []):
            if 'metadata' in result:
                metadata = result['metadata']
                sources.append({
                    'type': 'document',
                    'title': metadata.get('title', 'Unknown'),
                    'authors': metadata.get('authors', []),
                    'source': metadata.get('source', 'Database'),
                    'url': metadata.get('url'),
                    'publication_date': metadata.get('publication_date'),
                    'relevance_score': result.get('score', 0.0),
                    'chunk_id': metadata.get('chunk_id')
                })
        
        # Web search sources
        for result in knowledge.get('web_search', []):
            sources.append({
                'type': 'web',
                'title': result.get('title', 'Web Result'),
                'url': result.get('url'),
                'snippet': result.get('snippet'),
                'source': result.get('source', 'Web Search'),
                'relevance_score': result.get('score', 0.0)
            })
        
        return sources
    
    async def _update_memory(self, request: ChatRequest, response: ChatResponse, context: ConversationContext):
        """Update conversation memory"""
        try:
            if not settings.enable_memory:
                return
            
            await self.memory_manager.add_interaction(
                session_id=request.session_id,
                user_id=request.user_id,
                user_message=request.message,
                bot_response=response.response,
                metadata={
                    'request_id': request.id,
                    'processing_time': response.processing_time,
                    'confidence': response.confidence,
                    'models_used': response.models_used
                }
            )
            
        except Exception as e:
            self.logger.error(f"Failed to update memory: {e}")
    
    def _check_rate_limit(self, user_id: str) -> bool:
        """Check if user is within rate limits"""
        current_time = time.time()
        
        # Clean old requests (older than 1 minute)
        self.request_history = [
            (uid, timestamp) for uid, timestamp in self.request_history
            if current_time - timestamp < 60
        ]
        
        # Count recent requests for this user
        user_requests = sum(1 for uid, _ in self.request_history if uid == user_id)
        
        if user_requests >= self.max_requests_per_minute:
            self.logger.warning(f"Rate limit exceeded for user {user_id}")
            return False
        
        # Add current request
        self.request_history.append((user_id, current_time))
        return True
    
    def _update_metrics(self, processing_time: float, success: bool):
        """Update performance metrics"""
        self.request_count += 1
        
        if not success:
            self.error_count += 1
        
        # Update average response time
        if self.request_count == 1:
            self.average_response_time = processing_time
        else:
            self.average_response_time = (
                (self.average_response_time * (self.request_count - 1) + processing_time) / 
                self.request_count
            )
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get chatbot health status"""
        return {
            'status': self.state.value,
            'uptime': (datetime.now() - self.start_time).total_seconds(),
            'request_count': self.request_count,
            'error_count': self.error_count,
            'error_rate': self.error_count / self.request_count if self.request_count > 0 else 0.0,
            'average_response_time': self.average_response_time,
            'components_status': self.components_status,
            'memory_usage': self.memory_manager.get_memory_usage() if hasattr(self.memory_manager, 'get_memory_usage') else {},
            'gpu_status': self._get_gpu_status()
        }
    
    def _get_gpu_status(self) -> Dict[str, Any]:
        """Get GPU status information"""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_status = {}
                for i in range(torch.cuda.device_count()):
                    gpu_status[f'gpu_{i}'] = {
                        'name': torch.cuda.get_device_name(i),
                        'memory_allocated': torch.cuda.memory_allocated(i),
                        'memory_reserved': torch.cuda.memory_reserved(i),
                        'memory_total': torch.cuda.get_device_properties(i).total_memory
                    }
                return gpu_status
            else:
                return {'cuda_available': False}
        except Exception as e:
            return {'error': str(e)}
    
    async def shutdown(self):
        """Graceful shutdown of the chatbot"""
        try:
            self.logger.info("Shutting down Medical Chatbot...")
            self.state = ChatbotState.MAINTENANCE
            
            # Save any pending memory updates
            if hasattr(self.memory_manager, 'flush'):
                await self.memory_manager.flush()
            
            # Close model connections
            if hasattr(self.model_chain, 'close'):
                await self.model_chain.close()
            
            # Close vector database connections
            if hasattr(self.vector_retrieval, 'close'):
                await self.vector_retrieval.close()
            
            self.logger.info("Chatbot shutdown completed")
            
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")

# Utility functions for external use
async def create_chatbot_instance() -> MedicalChatbot:
    """Create and initialize a chatbot instance"""
    return MedicalChatbot()

async def process_message(
    message: str,
    user_id: str,
    session_id: str = None,
    images: List[bytes] = None,
    metadata: Dict[str, Any] = None
) -> ChatResponse:
    """Convenience function to process a single message"""
    chatbot = MedicalChatbot()
    
    request = ChatRequest(
        user_id=user_id,
        session_id=session_id or f"session_{user_id}_{int(time.time())}",
        message=message,
        images=images or [],
        metadata=metadata or {}
    )
    
    return await chatbot.process_chat_request(request)

if __name__ == "__main__":
    # Test the chatbot
    async def test_chatbot():
        chatbot = MedicalChatbot()
        
        test_request = ChatRequest(
            user_id="test_user",
            session_id="test_session",
            message="What are the symptoms of diabetes? Also, what medications are commonly prescribed?",
            require_sources=True
        )
        
        response = await chatbot.process_chat_request(test_request)
        print(json.dumps(response.to_dict(), indent=2, default=str))
    
    # Run test
    # asyncio.run(test_chatbot())
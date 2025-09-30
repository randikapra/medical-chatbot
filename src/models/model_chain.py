"""
Model Chain Implementation for Medical Chatbot
Multi-LLM processing pipeline with consensus building, fallback strategies, and task routing
"""

import asyncio
import logging
import time
import json
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field
from enum import Enum
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch

from config import (
    settings, model_config_manager, get_model_config, get_chain_config,
    ModelType, TaskType, ChainConfig
)
from .local_llm import LocalLlamaHandler
from .openai_client import OpenAIClient
from .gemini_client import GeminiClient  
from .claude_client import ClaudeClient
from .model_factory import ModelFactory
from ..core.query_processor import QueryType
from ..utils.logger import get_logger
from ..utils.exceptions import ModelError, ChainError
from ..utils.gpu_utils import GPUManager

logger = get_logger(__name__)

class ChainStrategy(str, Enum):
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    CONSENSUS = "consensus"
    ADAPTIVE = "adaptive"
    HIERARCHICAL = "hierarchical"

class ModelResponse(dataclass):
    """Response from a single model"""
    model_name: str
    response: str
    confidence: float = 0.0
    processing_time: float = 0.0
    tokens_used: int = 0
    cost: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    
    def is_valid(self) -> bool:
        """Check if response is valid"""
        return self.error is None and len(self.response.strip()) > 0

@dataclass
class ChainResponse:
    """Final response from the model chain"""
    response: str
    confidence: float = 0.0
    models_used: List[str] = field(default_factory=list)
    individual_responses: List[ModelResponse] = field(default_factory=list)
    consensus_score: float = 0.0
    processing_time: float = 0.0
    total_tokens: int = 0
    total_cost: float = 0.0
    strategy_used: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'response': self.response,
            'confidence': self.confidence,
            'models_used': self.models_used,
            'consensus_score': self.consensus_score,
            'processing_time': self.processing_time,
            'total_tokens': self.total_tokens,
            'total_cost': self.total_cost,
            'strategy_used': self.strategy_used,
            'individual_response_count': len(self.individual_responses),
            'metadata': self.metadata
        }

class ModelOrchestrator:
    """Orchestrates multiple models for a single task"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.model_factory = ModelFactory()
        self.gpu_manager = GPUManager()
        
        # Performance tracking
        self.model_stats = {}
        self.chain_stats = {}
        
    async def execute_sequential_chain(
        self, 
        models: List[str], 
        prompt: str, 
        context: Dict[str, Any]
    ) -> ChainResponse:
        """Execute models in sequence with fallback"""
        start_time = time.time()
        responses = []
        
        for model_name in models:
            try:
                self.logger.info(f"Executing sequential model: {model_name}")
                
                model_response = await self._execute_single_model(
                    model_name, prompt, context
                )
                responses.append(model_response)
                
                # If we get a good response, we can stop (or continue based on config)
                if model_response.is_valid() and model_response.confidence > 0.7:
                    break
                    
            except Exception as e:
                self.logger.error(f"Model {model_name} failed in sequential chain: {e}")
                error_response = ModelResponse(
                    model_name=model_name,
                    response="",
                    error=str(e)
                )
                responses.append(error_response)
                continue
        
        # Use the best valid response
        valid_responses = [r for r in responses if r.is_valid()]
        if not valid_responses:
            raise ChainError("No valid responses from sequential chain")
        
        best_response = max(valid_responses, key=lambda x: x.confidence)
        
        return ChainResponse(
            response=best_response.response,
            confidence=best_response.confidence,
            models_used=[r.model_name for r in valid_responses],
            individual_responses=responses,
            processing_time=time.time() - start_time,
            total_tokens=sum(r.tokens_used for r in responses),
            total_cost=sum(r.cost for r in responses),
            strategy_used="sequential"
        )
    
    async def execute_parallel_chain(
        self, 
        models: List[str], 
        prompt: str, 
        context: Dict[str, Any]
    ) -> ChainResponse:
        """Execute models in parallel"""
        start_time = time.time()
        
        # Create tasks for parallel execution
        tasks = []
        for model_name in models:
            task = self._execute_single_model_safe(model_name, prompt, context)
            tasks.append(task)
        
        # Execute all models in parallel
        self.logger.info(f"Executing {len(models)} models in parallel")
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        valid_responses = []
        error_responses = []
        
        for i, result in enumerate(responses):
            if isinstance(result, Exception):
                error_response = ModelResponse(
                    model_name=models[i],
                    response="",
                    error=str(result)
                )
                error_responses.append(error_response)
            elif isinstance(result, ModelResponse) and result.is_valid():
                valid_responses.append(result)
            else:
                error_responses.append(result)
        
        if not valid_responses:
            raise ChainError("No valid responses from parallel chain")
        
        # Select best response based on confidence
        best_response = max(valid_responses, key=lambda x: x.confidence)
        all_responses = valid_responses + error_responses
        
        return ChainResponse(
            response=best_response.response,
            confidence=best_response.confidence,
            models_used=[r.model_name for r in valid_responses],
            individual_responses=all_responses,
            processing_time=time.time() - start_time,
            total_tokens=sum(r.tokens_used for r in all_responses),
            total_cost=sum(r.cost for r in all_responses),
            strategy_used="parallel"
        )
    
    async def execute_consensus_chain(
        self, 
        models: List[str], 
        prompt: str, 
        context: Dict[str, Any],
        consensus_threshold: float = 0.6
    ) -> ChainResponse:
        """Execute models and build consensus"""
        start_time = time.time()
        
        # First, execute all models in parallel
        parallel_response = await self.execute_parallel_chain(models, prompt, context)
        valid_responses = [r for r in parallel_response.individual_responses if r.is_valid()]
        
        if len(valid_responses) < 2:
            # Not enough responses for consensus, return best single response
            return parallel_response
        
        # Build consensus
        consensus_result = await self._build_consensus(
            valid_responses, consensus_threshold, context
        )
        
        return ChainResponse(
            response=consensus_result['response'],
            confidence=consensus_result['confidence'],
            models_used=[r.model_name for r in valid_responses],
            individual_responses=parallel_response.individual_responses,
            consensus_score=consensus_result['consensus_score'],
            processing_time=time.time() - start_time,
            total_tokens=parallel_response.total_tokens,
            total_cost=parallel_response.total_cost,
            strategy_used="consensus",
            metadata={
                'consensus_method': consensus_result['method'],
                'agreement_level': consensus_result['agreement_level']
            }
        )
    
    async def execute_adaptive_chain(
        self, 
        models: List[str], 
        prompt: str, 
        context: Dict[str, Any]
    ) -> ChainResponse:
        """Adaptively choose strategy based on context"""
        
        # Determine best strategy based on context
        query_type = context.get('query_type', 'general')
        complexity = await self._assess_query_complexity(prompt, context)
        urgency = context.get('priority', 'normal')
        
        if urgency == 'emergency':
            # Fast parallel execution for emergencies
            return await self.execute_parallel_chain(models[:2], prompt, context)
        elif complexity > 0.8 or query_type in ['medical_diagnosis', 'drug_information']:
            # High complexity - use consensus
            return await self.execute_consensus_chain(models, prompt, context)
        elif len(models) > 3:
            # Many models available - use hierarchical
            return await self.execute_hierarchical_chain(models, prompt, context)
        else:
            # Default to sequential with fallback
            return await self.execute_sequential_chain(models, prompt, context)
    
    async def execute_hierarchical_chain(
        self, 
        models: List[str], 
        prompt: str, 
        context: Dict[str, Any]
    ) -> ChainResponse:
        """Execute models in hierarchical order (fast->slow, local->cloud)"""
        start_time = time.time()
        
        # Sort models by priority and speed
        sorted_models = await self._sort_models_hierarchically(models, context)
        
        # Execute in tiers
        tier1_models = sorted_models[:2]  # Fast models first
        tier2_models = sorted_models[2:]  # Slower/more expensive models
        
        # Try tier 1 first
        tier1_response = await self.execute_parallel_chain(tier1_models, prompt, context)
        
        # Check if tier 1 response is good enough
        if (tier1_response.confidence > 0.8 and 
            len([r for r in tier1_response.individual_responses if r.is_valid()]) >= 1):
            return tier1_response
        
        # If not satisfied, try tier 2
        if tier2_models:
            self.logger.info("Tier 1 insufficient, escalating to tier 2")
            tier2_response = await self.execute_parallel_chain(tier2_models, prompt, context)
            
            # Combine best from both tiers
            all_responses = tier1_response.individual_responses + tier2_response.individual_responses
            valid_responses = [r for r in all_responses if r.is_valid()]
            
            if valid_responses:
                best_response = max(valid_responses, key=lambda x: x.confidence)
                
                return ChainResponse(
                    response=best_response.response,
                    confidence=best_response.confidence,
                    models_used=[r.model_name for r in valid_responses],
                    individual_responses=all_responses,
                    processing_time=time.time() - start_time,
                    total_tokens=tier1_response.total_tokens + tier2_response.total_tokens,
                    total_cost=tier1_response.total_cost + tier2_response.total_cost,
                    strategy_used="hierarchical"
                )
        
        return tier1_response
    
    async def _execute_single_model(
        self, 
        model_name: str, 
        prompt: str, 
        context: Dict[str, Any]
    ) -> ModelResponse:
        """Execute a single model"""
        start_time = time.time()
        
        try:
            # Get model instance
            model = await self.model_factory.get_model(model_name)
            if not model:
                raise ModelError(f"Model {model_name} not available")
            
            # Prepare input
            model_input = await self._prepare_model_input(prompt, context, model_name)
            
            # Execute model
            result = await model.generate(model_input)
            
            # Calculate confidence score
            confidence = await self._calculate_confidence(result, model_name, context)
            
            return ModelResponse(
                model_name=model_name,
                response=result.get('response', ''),
                confidence=confidence,
                processing_time=time.time() - start_time,
                tokens_used=result.get('tokens_used', 0),
                cost=result.get('cost', 0.0),
                metadata=result.get('metadata', {})
            )
            
        except Exception as e:
            self.logger.error(f"Model {model_name} execution failed: {e}")
            return ModelResponse(
                model_name=model_name,
                response="",
                processing_time=time.time() - start_time,
                error=str(e)
            )
    
    async def _execute_single_model_safe(
        self, 
        model_name: str, 
        prompt: str, 
        context: Dict[str, Any]
    ) -> ModelResponse:
        """Safe wrapper for single model execution"""
        try:
            return await self._execute_single_model(model_name, prompt, context)
        except Exception as e:
            return ModelResponse(
                model_name=model_name,
                response="",
                error=str(e)
            )
    
    async def _prepare_model_input(
        self, 
        prompt: str, 
        context: Dict[str, Any], 
        model_name: str
    ) -> Dict[str, Any]:
        """Prepare input for specific model"""
        model_config = get_model_config(model_name)
        
        base_input = {
            'prompt': prompt,
            'max_tokens': context.get('max_tokens', model_config.max_tokens if model_config else 2048),
            'temperature': model_config.temperature if model_config else 0.7,
            'top_p': model_config.top_p if model_config else 0.9,
        }
        
        # Add model-specific context
        if 'conversation_history' in context:
            base_input['conversation_history'] = context['conversation_history']
        
        if 'knowledge' in context:
            base_input['knowledge_context'] = context['knowledge']
        
        # Add medical context for medical models
        if model_name in ['local_llama_medical', 'gemini_pro']:
            base_input['medical_context'] = True
            base_input['query_type'] = context.get('query_type', 'general')
        
        return base_input
    
    async def _calculate_confidence(
        self, 
        result: Dict[str, Any], 
        model_name: str, 
        context: Dict[str, Any]
    ) -> float:
        """Calculate confidence score for model response"""
        try:
            confidence = 0.5  # Base confidence
            
            response = result.get('response', '')
            
            # Length-based confidence (reasonable response length)
            if 50 <= len(response) <= 2000:
                confidence += 0.2
            
            # Model-specific confidence adjustments
            model_config = get_model_config(model_name)
            if model_config:
                # Specialized models get higher confidence for their tasks
                query_type = context.get('query_type', 'general')
                if query_type in [t.value for t in model_config.specialized_tasks]:
                    confidence += 0.2
            
            # Response quality indicators
            if any(word in response.lower() for word in ['according to', 'research shows', 'studies indicate']):
                confidence += 0.1
            
            # Medical disclaimer presence (good for medical responses)
            if 'medical' in context.get('query_type', '') and 'consult' in response.lower():
                confidence += 0.1
            
            # Penalize very short or very long responses
            if len(response) < 20:
                confidence -= 0.3
            elif len(response) > 3000:
                confidence -= 0.1
            
            return max(0.0, min(1.0, confidence))
            
        except Exception as e:
            self.logger.error(f"Confidence calculation failed: {e}")
            return 0.5
    
    async def _build_consensus(
        self, 
        responses: List[ModelResponse], 
        threshold: float,
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Build consensus from multiple model responses"""
        try:
            if len(responses) < 2:
                return {
                    'response': responses[0].response if responses else '',
                    'confidence': responses[0].confidence if responses else 0.0,
                    'consensus_score': 0.0,
                    'method': 'single_response',
                    'agreement_level': 'none'
                }
            
            # For now, use weighted voting based on confidence
            # In production, you might use more sophisticated consensus methods
            
            weighted_responses = []
            for response in responses:
                weighted_responses.append({
                    'response': response.response,
                    'weight': response.confidence,
                    'model': response.model_name
                })
            
            # Find the response with highest weighted score
            best_response = max(weighted_responses, key=lambda x: x['weight'])
            
            # Calculate consensus score based on agreement
            consensus_score = await self._calculate_consensus_score(responses)
            
            # Determine agreement level
            if consensus_score >= 0.8:
                agreement_level = 'high'
            elif consensus_score >= 0.6:
                agreement_level = 'medium'
            else:
                agreement_level = 'low'
            
            # If consensus is too low, try to synthesize responses
            if consensus_score < threshold:
                synthesized_response = await self._synthesize_responses(responses, context)
                if synthesized_response:
                    return {
                        'response': synthesized_response,
                        'confidence': consensus_score,
                        'consensus_score': consensus_score,
                        'method': 'synthesis',
                        'agreement_level': agreement_level
                    }
            
            return {
                'response': best_response['response'],
                'confidence': best_response['weight'],
                'consensus_score': consensus_score,
                'method': 'weighted_voting',
                'agreement_level': agreement_level
            }
            
        except Exception as e:
            self.logger.error(f"Consensus building failed: {e}")
            # Fallback to highest confidence response
            best = max(responses, key=lambda x: x.confidence)
            return {
                'response': best.response,
                'confidence': best.confidence,
                'consensus_score': 0.0,
                'method': 'fallback',
                'agreement_level': 'error'
            }
    
    async def _calculate_consensus_score(self, responses: List[ModelResponse]) -> float:
        """Calculate how much the responses agree with each other"""
        try:
            if len(responses) < 2:
                return 1.0
            
            # Simple similarity based on response length and key phrases
            # In production, you might use semantic similarity
            
            valid_responses = [r.response.lower() for r in responses if r.is_valid()]
            if len(valid_responses) < 2:
                return 0.5
            
            # Calculate average confidence
            avg_confidence = sum(r.confidence for r in responses if r.is_valid()) / len(valid_responses)
            
            # Simple text similarity (this could be improved with embeddings)
            similarity_scores = []
            for i, resp1 in enumerate(valid_responses):
                for resp2 in valid_responses[i+1:]:
                    # Count common words
                    words1 = set(resp1.split())
                    words2 = set(resp2.split())
                    
                    if len(words1) > 0 and len(words2) > 0:
                        similarity = len(words1 & words2) / len(words1 | words2)
                        similarity_scores.append(similarity)
            
            text_similarity = sum(similarity_scores) / len(similarity_scores) if similarity_scores else 0.5
            
            # Combine confidence and text similarity
            consensus_score = (avg_confidence * 0.6) + (text_similarity * 0.4)
            
            return max(0.0, min(1.0, consensus_score))
            
        except Exception as e:
            self.logger.error(f"Consensus score calculation failed: {e}")
            return 0.5
    
    async def _synthesize_responses(
        self, 
        responses: List[ModelResponse], 
        context: Dict[str, Any]
    ) -> Optional[str]:
        """Synthesize multiple responses into a coherent answer"""
        try:
            # This is a placeholder for response synthesis
            # In production, you might use a dedicated synthesis model
            
            valid_responses = [r for r in responses if r.is_valid()]
            if not valid_responses:
                return None
            
            # Simple synthesis: combine unique insights
            combined_content = []
            seen_phrases = set()
            
            for response in sorted(valid_responses, key=lambda x: x.confidence, reverse=True):
                sentences = response.response.split('.')
                for sentence in sentences:
                    sentence = sentence.strip()
                    if len(sentence) > 20:
                        # Simple deduplication
                        key_phrase = sentence[:50].lower()
                        if key_phrase not in seen_phrases:
                            combined_content.append(sentence)
                            seen_phrases.add(key_phrase)
            
            if combined_content:
                return '. '.join(combined_content[:5]) + '.'  # Limit to 5 sentences
            
            return None
            
        except Exception as e:
            self.logger.error(f"Response synthesis failed: {e}")
            return None
    
    async def _assess_query_complexity(self, prompt: str, context: Dict[str, Any]) -> float:
        """Assess query complexity to determine processing strategy"""
        try:
            complexity = 0.0
            
            # Length-based complexity
            if len(prompt) > 200:
                complexity += 0.3
            elif len(prompt) > 100:
                complexity += 0.1
            
            # Multi-question complexity
            question_marks = prompt.count('?')
            if question_marks > 1:
                complexity += 0.2 * question_marks
            
            # Medical complexity indicators
            medical_terms = ['diagnosis', 'symptoms', 'medication', 'treatment', 'condition', 'disease']
            medical_count = sum(1 for term in medical_terms if term in prompt.lower())
            complexity += medical_count * 0.1
            
            # Context complexity
            if context.get('conversation_history'):
                complexity += 0.2
            
            if context.get('knowledge'):
                complexity += 0.1
            
            return max(0.0, min(1.0, complexity))
            
        except Exception as e:
            self.logger.error(f"Complexity assessment failed: {e}")
            return 0.5
    
    async def _sort_models_hierarchically(
        self, 
        models: List[str], 
        context: Dict[str, Any]
    ) -> List[str]:
        """Sort models by speed, cost, and appropriateness"""
        try:
            model_priorities = {}
            
            for model_name in models:
                config = get_model_config(model_name)
                if not config:
                    model_priorities[model_name] = 5  # Default priority
                    continue
                
                priority = config.priority
                
                # Adjust priority based on task specialization
                query_type = context.get('query_type', 'general')
                if query_type in [t.value for t in config.specialized_tasks]:
                    priority -= 1  # Higher priority (lower number)
                
                # Local models get higher priority for speed
                if config.model_type == ModelType.LOCAL_LLAMA:
                    priority -= 0.5
                
                model_priorities[model_name] = priority
            
            # Sort by priority (lower number = higher priority)
            return sorted(models, key=lambda x: model_priorities.get(x, 5))
            
        except Exception as e:
            self.logger.error(f"Model sorting failed: {e}")
            return models

class ModelChain:
    """Main model chain orchestrator"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.orchestrator = ModelOrchestrator()
        
        # Chain execution statistics
        self.execution_stats = {
            'total_executions': 0,
            'successful_executions': 0,
            'failed_executions': 0,
            'average_response_time': 0.0,
            'strategy_usage': {}
        }
        
        self.logger.info("Model chain initialized successfully")
    
    async def process(
        self,
        input_data: Dict[str, Any],
        chain_config: Optional[ChainConfig] = None,
        preferred_models: List[str] = None
    ) -> ChainResponse:
        """Main processing method for the model chain"""
        start_time = time.time()
        
        try:
            self.logger.info(f"Processing chain request with strategy: {chain_config.strategy if chain_config else 'auto'}")
            
            # Determine models to use
            models = await self._select_models(input_data, chain_config, preferred_models)
            if not models:
                raise ChainError("No suitable models available")
            
            # Determine strategy
            strategy = await self._determine_strategy(input_data, chain_config, models)
            
            # Prepare prompt and context
            prompt = await self._prepare_prompt(input_data)
            context = await self._prepare_context(input_data)
            
            # Execute chain based on strategy
            response = await self._execute_chain(strategy, models, prompt, context)
            
            # Update statistics
            self._update_stats(strategy, True, time.time() - start_time)
            
            self.logger.info(f"Chain execution completed successfully in {response.processing_time:.2f}s")
            return response
            
        except Exception as e:
            self._update_stats("unknown", False, time.time() - start_time)
            self.logger.error(f"Chain processing failed: {e}")
            
            # Return error response
            return ChainResponse(
                response=f"I apologize, but I encountered an error processing your request: {str(e)}",
                confidence=0.0,
                models_used=[],
                processing_time=time.time() - start_time,
                strategy_used="error",
                metadata={'error': str(e)}
            )
    
    async def _select_models(
        self,
        input_data: Dict[str, Any],
        chain_config: Optional[ChainConfig],
        preferred_models: List[str]
    ) -> List[str]:
        """Select appropriate models for the task"""
        try:
            # Start with preferred models if provided
            if preferred_models:
                selected = preferred_models.copy()
            elif chain_config and chain_config.models:
                selected = chain_config.models.copy()
            else:
                # Auto-select based on query type
                selected = await self._auto_select_models(input_data)
            
            # Filter out unavailable models
            available_models = []
            for model_name in selected:
                if await self._is_model_available(model_name):
                    available_models.append(model_name)
                else:
                    self.logger.warning(f"Model {model_name} is not available")
            
            # Ensure we have at least one model
            if not available_models:
                # Fallback to any available model
                all_models = model_config_manager.get_enabled_models()
                for model_name in all_models:
                    if await self._is_model_available(model_name):
                        available_models.append(model_name)
                        break
            
            self.logger.info(f"Selected models: {available_models}")
            return available_models
            
        except Exception as e:
            self.logger.error(f"Model selection failed: {e}")
            return []
    
    async def _auto_select_models(self, input_data: Dict[str, Any]) -> List[str]:
        """Automatically select models based on input data"""
        query_type = input_data.get('query_type', 'general')
        
        # Define model preferences for different query types
        model_preferences = {
            'medical_diagnosis': ['local_llama_medical', 'gemini_pro', 'claude_sonnet'],
            'drug_information': ['claude_sonnet', 'local_llama_medical', 'openai_gpt4'],
            'symptom_inquiry': ['local_llama_medical', 'gemini_pro'],
            'emergency': ['local_llama_medical', 'openai_gpt4', 'gemini_pro'],
            'general_question': ['local_llama_7b', 'openai_gpt4'],
            'image_analysis': ['vision_medical', 'gemini_pro']
        }
        
        return model_preferences.get(query_type, ['local_llama_7b', 'openai_gpt4'])
    
    async def _is_model_available(self, model_name: str) -> bool:
        """Check if a model is available"""
        try:
            model_config = get_model_config(model_name)
            return model_config is not None and model_config.enabled
        except Exception:
            return False
    
    async def _determine_strategy(
        self,
        input_data: Dict[str, Any],
        chain_config: Optional[ChainConfig],
        models: List[str]
    ) -> ChainStrategy:
        """Determine the best execution strategy"""
        if chain_config and chain_config.strategy:
            try:
                return ChainStrategy(chain_config.strategy)
            except ValueError:
                self.logger.warning(f"Unknown strategy: {chain_config.strategy}, using adaptive")
        
        # Auto-determine strategy
        priority = input_data.get('priority', 'normal')
        query_type = input_data.get('query_type', 'general')
        
        if priority == 'emergency':
            return ChainStrategy.PARALLEL
        elif query_type in ['medical_diagnosis', 'drug_information'] and len(models) >= 2:
            return ChainStrategy.CONSENSUS
        elif len(models) > 3:
            return ChainStrategy.HIERARCHICAL
        else:
            return ChainStrategy.SEQUENTIAL
    
    async def _prepare_prompt(self, input_data: Dict[str, Any]) -> str:
        """Prepare the prompt for models"""
        base_query = input_data.get('query', '')
        query_type = input_data.get('query_type', 'general')
        
        # Add context and instructions based on query type
        prompt_parts = []
        
        # System instruction based on query type
        if query_type == 'medical_diagnosis':
            prompt_parts.append(
                "You are a medical AI assistant. Provide accurate medical information "
                "based on established medical knowledge. Always recommend consulting "
                "healthcare professionals for proper diagnosis."
            )
        elif query_type == 'drug_information':
            prompt_parts.append(
                "Provide accurate pharmaceutical information including indications, "
                "contraindications, side effects, and drug interactions. Emphasize "
                "the importance of consulting healthcare providers."
            )
        elif query_type == 'emergency':
            prompt_parts.append(
                "This is a potential medical emergency. Provide immediate guidance "
                "while strongly advising to seek emergency medical care."
            )
        
        # Add knowledge context if available
        if 'knowledge_context' in input_data:
            knowledge = input_data['knowledge_context']
            if knowledge.get('vector_results'):
                prompt_parts.append("\nRelevant medical knowledge:")
                for result in knowledge['vector_results'][:3]:  # Top 3 results
                    if 'metadata' in result and 'chunk_text' in result['metadata']:
                        prompt_parts.append(f"- {result['metadata']['chunk_text'][:200]}...")
        
        # Add conversation history if available
        if 'conversation_history' in input_data:
            history = input_data['conversation_history'][-3:]  # Last 3 exchanges
            if history:
                prompt_parts.append("\nRecent conversation context:")
                for msg in history:
                    role = "User" if msg.get('message_type') == 'user' else "Assistant"
                    content = msg.get('content', '')[:100]
                    prompt_parts.append(f"{role}: {content}...")
        
        # Add the main query
        prompt_parts.append(f"\nUser query: {base_query}")
        
        # Add specific instructions
        prompt_parts.append(
            "\nPlease provide a comprehensive, accurate response with appropriate "
            "medical disclaimers when relevant. Cite sources when possible."
        )
        
        return "\n".join(prompt_parts)
    
    async def _prepare_context(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare context for model execution"""
        return {
            'query_type': input_data.get('query_type', 'general'),
            'priority': input_data.get('priority', 'normal'),
            'max_tokens': input_data.get('max_tokens', 2048),
            'conversation_history': input_data.get('conversation_history', []),
            'knowledge': input_data.get('knowledge_context', {}),
            'user_preferences': input_data.get('user_preferences', {}),
            'medical_context': input_data.get('query_type', '').startswith('medical')
        }
    
    async def _execute_chain(
        self,
        strategy: ChainStrategy,
        models: List[str],
        prompt: str,
        context: Dict[str, Any]
    ) -> ChainResponse:
        """Execute the chain with the specified strategy"""
        if strategy == ChainStrategy.SEQUENTIAL:
            return await self.orchestrator.execute_sequential_chain(models, prompt, context)
        elif strategy == ChainStrategy.PARALLEL:
            return await self.orchestrator.execute_parallel_chain(models, prompt, context)
        elif strategy == ChainStrategy.CONSENSUS:
            return await self.orchestrator.execute_consensus_chain(models, prompt, context)
        elif strategy == ChainStrategy.ADAPTIVE:
            return await self.orchestrator.execute_adaptive_chain(models, prompt, context)
        elif strategy == ChainStrategy.HIERARCHICAL:
            return await self.orchestrator.execute_hierarchical_chain(models, prompt, context)
        else:
            # Fallback to sequential
            return await self.orchestrator.execute_sequential_chain(models, prompt, context)
    
    def _update_stats(self, strategy: str, success: bool, processing_time: float):
        """Update execution statistics"""
        self.execution_stats['total_executions'] += 1
        
        if success:
            self.execution_stats['successful_executions'] += 1
        else:
            self.execution_stats['failed_executions'] += 1
        
        # Update average response time
        total = self.execution_stats['total_executions']
        current_avg = self.execution_stats['average_response_time']
        self.execution_stats['average_response_time'] = (
            (current_avg * (total - 1) + processing_time) / total
        )
        
        # Update strategy usage
        if strategy not in self.execution_stats['strategy_usage']:
            self.execution_stats['strategy_usage'][strategy] = 0
        self.execution_stats['strategy_usage'][strategy] += 1
    
    def get_chain_stats(self) -> Dict[str, Any]:
        """Get chain execution statistics"""
        return self.execution_stats.copy()
    
    async def close(self):
        """Close model chain and cleanup resources"""
        try:
            self.logger.info("Closing model chain...")
            # Close model factory
            if hasattr(self.orchestrator.model_factory, 'close'):
                await self.orchestrator.model_factory.close()
            self.logger.info("Model chain closed successfully")
        except Exception as e:
            self.logger.error(f"Error closing model chain: {e}")

# Utility functions
async def create_model_chain() -> ModelChain:
    """Create and initialize model chain"""
    return ModelChain()

async def process_simple_query(
    query: str,
    query_type: str = "general",
    models: List[str] = None
) -> ChainResponse:
    """Simple utility to process a query with the model chain"""
    chain = ModelChain()
    
    input_data = {
        'query': query,
        'query_type': query_type,
        'priority': 'normal'
    }
    
    chain_config = None
    if models:
        chain_config = ChainConfig(
            name="custom",
            models=models,
            strategy="consensus" if len(models) > 1 else "sequential"
        )
    
    return await chain.process(input_data, chain_config)

if __name__ == "__main__":
    # Test model chain
    async def test_model_chain():
        chain = ModelChain()
        
        test_input = {
            'query': 'What are the symptoms and treatment options for Type 2 diabetes?',
            'query_type': 'medical_diagnosis',
            'priority': 'normal',
            'max_tokens': 2048
        }
        
        response = await chain.process(test_input)
        
        print("Chain Response:")
        print("=" * 50)
        print(f"Response: {response.response[:200]}...")
        print(f"Confidence: {response.confidence}")
        print(f"Models Used: {response.models_used}")
        print(f"Strategy: {response.strategy_used}")
        print(f"Processing Time: {response.processing_time:.2f}s")
        print(f"Consensus Score: {response.consensus_score}")
        
        # Print stats
        print("\nChain Statistics:")
        print(json.dumps(chain.get_chain_stats(), indent=2))
    
    # Run test
    # asyncio.run(test_model_chain())
"""
OpenAI API Client for Medical Chatbot
Handles OpenAI GPT models with rate limiting, error handling, and cost tracking
"""

import asyncio
import logging
import time
import json
from typing import Dict, List, Optional, Any, Union
import aiohttp
import tiktoken
from datetime import datetime, timedelta
import backoff

from config import OpenAIConfig, settings
from ..utils.logger import get_logger
from ..utils.exceptions import ModelError, RateLimitError

logger = get_logger(__name__)

class TokenCounter:
    """Utility for counting OpenAI tokens"""
    
    def __init__(self):
        self.encoders = {}
    
    def get_encoder(self, model_name: str):
        """Get or create tokenizer for model"""
        if model_name not in self.encoders:
            try:
                # Map model names to encoding names
                if "gpt-4" in model_name:
                    encoding_name = "cl100k_base"
                elif "gpt-3.5" in model_name:
                    encoding_name = "cl100k_base"
                else:
                    encoding_name = "cl100k_base"  # Default
                
                self.encoders[model_name] = tiktoken.get_encoding(encoding_name)
            except Exception as e:
                logger.warning(f"Failed to load encoder for {model_name}: {e}")
                self.encoders[model_name] = tiktoken.get_encoding("cl100k_base")
        
        return self.encoders[model_name]
    
    def count_tokens(self, text: str, model_name: str) -> int:
        """Count tokens for given text and model"""
        try:
            encoder = self.get_encoder(model_name)
            return len(encoder.encode(text))
        except Exception as e:
            logger.warning(f"Token counting failed: {e}")
            # Rough estimation: 1 token ≈ 4 characters
            return len(text) // 4

class RateLimiter:
    """Rate limiter for OpenAI API calls"""
    
    def __init__(self, requests_per_minute: int, tokens_per_minute: int):
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        
        # Sliding window tracking
        self.request_times = []
        self.token_usage = []  # (timestamp, token_count)
        
        # Current usage
        self.current_requests = 0
        self.current_tokens = 0
        
        # Lock for thread safety
        self._lock = asyncio.Lock()
    
    async def wait_if_needed(self, estimated_tokens: int = 0):
        """Wait if rate limits would be exceeded"""
        async with self._lock:
            current_time = time.time()
            
            # Clean old entries (older than 1 minute)
            cutoff_time = current_time - 60
            
            self.request_times = [t for t in self.request_times if t > cutoff_time]
            self.token_usage = [(t, tokens) for t, tokens in self.token_usage if t > cutoff_time]
            
            # Calculate current usage
            current_requests = len(self.request_times)
            current_tokens = sum(tokens for _, tokens in self.token_usage)
            
            # Check if we need to wait
            wait_time = 0
            
            # Check request limit
            if current_requests >= self.requests_per_minute:
                oldest_request = min(self.request_times)
                wait_time = max(wait_time, oldest_request + 60 - current_time)
            
            # Check token limit
            if current_tokens + estimated_tokens > self.tokens_per_minute:
                if self.token_usage:
                    oldest_token_time = min(t for t, _ in self.token_usage)
                    wait_time = max(wait_time, oldest_token_time + 60 - current_time)
            
            # Wait if necessary
            if wait_time > 0:
                logger.info(f"Rate limit reached, waiting {wait_time:.2f} seconds")
                await asyncio.sleep(wait_time)
    
    async def record_request(self, tokens_used: int):
        """Record a completed request"""
        async with self._lock:
            current_time = time.time()
            self.request_times.append(current_time)
            self.token_usage.append((current_time, tokens_used))

class OpenAIClient:
    """OpenAI API client with medical optimization"""
    
    def __init__(self, config: OpenAIConfig):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        
        # HTTP session
        self.session = None
        
        # Utilities
        self.token_counter = TokenCounter()
        self.rate_limiter = RateLimiter(
            requests_per_minute=config.rate_limit_rpm,
            tokens_per_minute=config.rate_limit_tpm
        )
        
        # Cost tracking (approximate costs per 1K tokens)
        self.cost_per_1k_tokens = self._get_cost_rates()
        
        # Performance tracking
        self.total_requests = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        self.average_response_time = 0.0
        self.failed_requests = 0
        
        self.logger.info(f"OpenAI client initialized for {config.name}")
    
    def _get_cost_rates(self) -> Dict[str, Dict[str, float]]:
        """Get cost rates for different OpenAI models"""
        return {
            "gpt-4-1106-preview": {"input": 0.01, "output": 0.03},
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-3.5-turbo-1106": {"input": 0.001, "output": 0.002},
            "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002}
        }
    
    async def initialize(self):
        """Initialize the OpenAI client"""
        try:
            # Create HTTP session
            timeout = aiohttp.ClientTimeout(total=self.config.request_timeout)
            self.session = aiohttp.ClientSession(
                timeout=timeout,
                headers={
                    "Authorization": f"Bearer {self.config.api_key.get_secret_value()}",
                    "Content-Type": "application/json",
                    "User-Agent": "medical-chatbot/1.0"
                }
            )
            
            # Add organization header if provided
            if self.config.organization:
                self.session.headers["OpenAI-Organization"] = self.config.organization
            
            # Test connection
            await self._test_connection()
            
            self.logger.info(f"OpenAI client initialized successfully")
            
        except Exception as e:
            self.logger.error(f"OpenAI client initialization failed: {e}")
            await self.cleanup()
            raise ModelError(f"OpenAI initialization failed: {e}")
    
    async def _test_connection(self):
        """Test OpenAI API connection"""
        try:
            # Simple test request
            test_messages = [{"role": "user", "content": "Hello"}]
            
            payload = {
                "model": self.config.get_model_name(),
                "messages": test_messages,
                "max_tokens": 5,
                "temperature": 0
            }
            
            async with self.session.post(
                "https://api.openai.com/v1/chat/completions",
                json=payload
            ) as response:
                if response.status == 200:
                    self.logger.info("OpenAI API connection test successful")
                else:
                    error_text = await response.text()
                    raise ModelError(f"API test failed: {response.status} - {error_text}")
        
        except Exception as e:
            raise ModelError(f"Connection test failed: {e}")
    
    async def generate(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate response using OpenAI API"""
        start_time = time.time()
        
        try:
            # Validate input
            if 'prompt' not in input_data:
                raise ModelError("Prompt is required")
            
            # Prepare messages
            messages = self._prepare_messages(input_data)
            
            # Prepare request payload
            payload = self._prepare_payload(input_data, messages)
            
            # Estimate tokens for rate limiting
            estimated_tokens = self._estimate_tokens(messages, payload.get("max_tokens", 2048))
            
            # Wait for rate limits
            await self.rate_limiter.wait_if_needed(estimated_tokens)
            
            # Make API request with retries
            response_data = await self._make_api_request(payload)
            
            # Process response
            result = await self._process_response(response_data, start_time)
            
            # Record request for rate limiting
            await self.rate_limiter.record_request(result['tokens_used'])
            
            # Update statistics
            self._update_stats(result, True, time.time() - start_time)
            
            return result
            
        except Exception as e:
            generation_time = time.time() - start_time
            self._update_stats({}, False, generation_time)
            self.logger.error(f"OpenAI generation failed: {e}")
            raise ModelError(f"OpenAI generation failed: {e}")
    
    def _prepare_messages(self, input_data: Dict[str, Any]) -> List[Dict[str, str]]:
        """Prepare messages for OpenAI chat completion"""
        messages = []
        
        # Add system message for medical context
        if input_data.get('medical_context', False):
            system_message = self._get_medical_system_message(input_data)
            messages.append({"role": "system", "content": system_message})
        
        # Add conversation history
        if 'conversation_history' in input_data:
            history = input_data['conversation_history'][-10:]  # Last 10 messages
            for msg in history:
                role = "user" if msg.get('message_type') == 'user' else "assistant"
                content = msg.get('content', '')
                if content.strip():
                    messages.append({"role": role, "content": content})
        
        # Add knowledge context if available
        knowledge_context = self._prepare_knowledge_context(input_data)
        if knowledge_context:
            messages.append({"role": "system", "content": knowledge_context})
        
        # Add main prompt
        messages.append({"role": "user", "content": input_data['prompt']})
        
        return messages
    
    def _get_medical_system_message(self, input_data: Dict[str, Any]) -> str:
        """Get system message for medical queries"""
        query_type = input_data.get('query_type', 'general')
        
        base_message = (
            "You are a knowledgeable medical AI assistant. Provide accurate, "
            "evidence-based medical information while always emphasizing the "
            "importance of consulting qualified healthcare professionals for "
            "proper diagnosis and treatment."
        )
        
        if query_type == 'medical_diagnosis':
            base_message += (
                " When discussing potential diagnoses, present information as "
                "educational content and always recommend professional evaluation."
            )
        elif query_type == 'drug_information':
            base_message += (
                " When providing medication information, include important "
                "safety considerations and emphasize consulting healthcare providers."
            )
        elif query_type == 'emergency':
            base_message += (
                " This appears to be an emergency situation. Provide immediate "
                "guidance while strongly recommending seeking emergency medical care."
            )
        
        base_message += (
            " Always include appropriate medical disclaimers and cite credible "
            "sources when possible."
        )
        
        return base_message
    
    def _prepare_knowledge_context(self, input_data: Dict[str, Any]) -> Optional[str]:
        """Prepare knowledge context from retrieved information"""
        knowledge = input_data.get('knowledge_context', {})
        
        if not knowledge:
            return None
        
        context_parts = []
        
        # Add vector search results
        if 'vector_results' in knowledge:
            context_parts.append("Relevant medical information:")
            for i, result in enumerate(knowledge['vector_results'][:3], 1):
                if 'metadata' in result:
                    metadata = result['metadata']
                    title = metadata.get('title', 'Medical Document')
                    content = metadata.get('chunk_text', '')[:300]
                    authors = metadata.get('authors', [])
                    
                    context_parts.append(f"{i}. {title}")
                    if authors:
                        context_parts.append(f"   Authors: {', '.join(authors[:2])}")
                    if content:
                        context_parts.append(f"   Content: {content}...")
                    context_parts.append("")
        
        # Add web search results
        if 'web_search' in knowledge:
            context_parts.append("Recent web information:")
            for i, result in enumerate(knowledge['web_search'][:2], 1):
                title = result.get('title', 'Web Result')
                snippet = result.get('snippet', '')[:200]
                url = result.get('url', '')
                
                context_parts.append(f"{i}. {title}")
                if snippet:
                    context_parts.append(f"   Summary: {snippet}...")
                if url:
                    context_parts.append(f"   Source: {url}")
                context_parts.append("")
        
        return "\n".join(context_parts) if context_parts else None
    
    def _prepare_payload(self, input_data: Dict[str, Any], messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Prepare API request payload"""
        model_name = self.config.get_model_name()
        
        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": input_data.get('max_tokens', self.config.max_tokens),
            "temperature": input_data.get('temperature', self.config.temperature),
            "top_p": input_data.get('top_p', self.config.top_p),
            "presence_penalty": 0,
            "frequency_penalty": 0
        }
        
        # Add streaming if supported (for future use)
        # payload["stream"] = False
        
        # Add response format for structured outputs if needed
        if input_data.get('structured_output'):
            payload["response_format"] = {"type": "json_object"}
        
        return payload
    
    def _estimate_tokens(self, messages: List[Dict[str, str]], max_tokens: int) -> int:
        """Estimate total tokens for request"""
        model_name = self.config.get_model_name()
        
        # Count input tokens
        input_text = ""
        for message in messages:
            input_text += f"{message['role']}: {message['content']}\n"
        
        input_tokens = self.token_counter.count_tokens(input_text, model_name)
        
        # Add estimated output tokens
        estimated_total = input_tokens + max_tokens
        
        return estimated_total
    
    @backoff.on_exception(
        backoff.expo,
        (aiohttp.ClientError, asyncio.TimeoutError),
        max_tries=3,
        factor=2
    )
    async def _make_api_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make API request with retries and error handling"""
        try:
            async with self.session.post(
                "https://api.openai.com/v1/chat/completions",
                json=payload
            ) as response:
                
                response_text = await response.text()
                
                if response.status == 200:
                    return json.loads(response_text)
                elif response.status == 429:
                    # Rate limit error
                    error_data = json.loads(response_text) if response_text else {}
                    error_message = error_data.get('error', {}).get('message', 'Rate limit exceeded')
                    
                    # Extract retry-after header if available
                    retry_after = response.headers.get('Retry-After')
                    if retry_after:
                        await asyncio.sleep(int(retry_after))
                    else:
                        await asyncio.sleep(60)  # Default wait
                    
                    raise RateLimitError(f"OpenAI rate limit: {error_message}")
                
                elif response.status in [400, 401, 403]:
                    # Client errors that shouldn't be retried
                    error_data = json.loads(response_text) if response_text else {}
                    error_message = error_data.get('error', {}).get('message', 'API error')
                    raise ModelError(f"OpenAI API error {response.status}: {error_message}")
                
                else:
                    # Server errors that can be retried
                    raise aiohttp.ClientError(f"HTTP {response.status}: {response_text}")
        
        except json.JSONDecodeError as e:
            raise ModelError(f"Invalid JSON response from OpenAI: {e}")
        except asyncio.TimeoutError:
            raise ModelError("OpenAI API request timed out")
    
    async def _process_response(self, response_data: Dict[str, Any], start_time: float) -> Dict[str, Any]:
        """Process API response and extract relevant information"""
        try:
            # Extract response text
            choices = response_data.get('choices', [])
            if not choices:
                raise ModelError("No choices in OpenAI response")
            
            message = choices[0].get('message', {})
            response_text = message.get('content', '').strip()
            
            if not response_text:
                raise ModelError("Empty response from OpenAI")
            
            # Extract usage information
            usage = response_data.get('usage', {})
            input_tokens = usage.get('prompt_tokens', 0)
            output_tokens = usage.get('completion_tokens', 0)
            total_tokens = usage.get('total_tokens', input_tokens + output_tokens)
            
            # Calculate cost
            model_name = self.config.get_model_name()
            cost = self._calculate_cost(model_name, input_tokens, output_tokens)
            
            # Calculate generation time and speed
            generation_time = time.time() - start_time
            tokens_per_second = output_tokens / generation_time if generation_time > 0 else 0
            
            return {
                'response': response_text,
                'tokens_used': total_tokens,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'generation_time': generation_time,
                'tokens_per_second': tokens_per_second,
                'cost': cost,
                'metadata': {
                    'model_name': model_name,
                    'finish_reason': choices[0].get('finish_reason'),
                    'api_response_id': response_data.get('id'),
                    'created': response_data.get('created'),
                    'usage': usage
                }
            }
            
        except KeyError as e:
            raise ModelError(f"Missing key in OpenAI response: {e}")
        except Exception as e:
            raise ModelError(f"Response processing failed: {e}")
    
    def _calculate_cost(self, model_name: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost based on token usage"""
        try:
            rates = self.cost_per_1k_tokens.get(model_name, {"input": 0, "output": 0})
            
            input_cost = (input_tokens / 1000) * rates["input"]
            output_cost = (output_tokens / 1000) * rates["output"]
            
            return input_cost + output_cost
        
        except Exception as e:
            self.logger.warning(f"Cost calculation failed: {e}")
            return 0.0
    
    def _update_stats(self, result: Dict[str, Any], success: bool, response_time: float):
        """Update client statistics"""
        self.total_requests += 1
        
        if success:
            self.total_tokens += result.get('tokens_used', 0)
            self.total_cost += result.get('cost', 0.0)
            
            # Update average response time
            if self.average_response_time == 0:
                self.average_response_time = response_time
            else:
                self.average_response_time = (
                    0.9 * self.average_response_time + 0.1 * response_time
                )
        else:
            self.failed_requests += 1
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on OpenAI client"""
        try:
            # Test simple generation
            test_result = await self.generate({
                'prompt': 'Hello',
                'max_tokens': 5,
                'temperature': 0
            })
            
            success = len(test_result.get('response', '').strip()) > 0
            
            return {
                'status': 'healthy' if success else 'degraded',
                'model_name': self.config.get_model_name(),
                'total_requests': self.total_requests,
                'failed_requests': self.failed_requests,
                'success_rate': (self.total_requests - self.failed_requests) / max(1, self.total_requests),
                'average_response_time': round(self.average_response_time, 3),
                'total_cost': round(self.total_cost, 4),
                'total_tokens': self.total_tokens,
                'rate_limits': {
                    'requests_per_minute': self.config.rate_limit_rpm,
                    'tokens_per_minute': self.config.rate_limit_tpm
                },
                'test_generation': success
            }
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'reason': str(e),
                'model_name': self.config.get_model_name()
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get detailed client statistics"""
        return {
            'model_name': self.config.get_model_name(),
            'total_requests': self.total_requests,
            'failed_requests': self.failed_requests,
            'success_rate': (self.total_requests - self.failed_requests) / max(1, self.total_requests),
            'average_response_time': self.average_response_time,
            'total_tokens': self.total_tokens,
            'total_cost': self.total_cost,
            'average_cost_per_request': self.total_cost / max(1, self.total_requests - self.failed_requests),
            'rate_limits': {
                'requests_per_minute': self.config.rate_limit_rpm,
                'tokens_per_minute': self.config.rate_limit_tpm
            }
        }
    
    async def cleanup(self):
        """Cleanup client resources"""
        try:
            if self.session and not self.session.closed:
                await self.session.close()
                
            self.logger.info("OpenAI client cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Cleanup error: {e}")

# Utility functions
async def create_openai_client(config: OpenAIConfig) -> OpenAIClient:
    """Create and initialize OpenAI client"""
    client = OpenAIClient(config)
    await client.initialize()
    return client

async def test_openai_client(model_name: str = "openai_gpt4") -> bool:
    """Test OpenAI client"""
    try:
        from config import get_model_config
        config = get_model_config(model_name)
        
        if not isinstance(config, OpenAIConfig):
            print(f"Model {model_name} is not an OpenAI model")
            return False
        
        # Check if API key is set
        if not config.api_key.get_secret_value():
            print("OpenAI API key not set")
            return False
        
        client = OpenAIClient(config)
        await client.initialize()
        
        # Test generation
        result = await client.generate({
            'prompt': 'What is diabetes? Please provide a brief medical overview.',
            'max_tokens': 150,
            'medical_context': True,
            'query_type': 'medical_diagnosis'
        })
        
        print(f"Test successful!")
        print(f"Response: {result['response'][:200]}...")
        print(f"Tokens used: {result['tokens_used']}")
        print(f"Cost: ${result['cost']:.4f}")
        print(f"Response time: {result['generation_time']:.2f}s")
        
        await client.cleanup()
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False

async def estimate_openai_cost(
    prompt: str, 
    max_tokens: int = 2048, 
    model_name: str = "gpt-4"
) -> Dict[str, float]:
    """Estimate cost for OpenAI request"""
    counter = TokenCounter()
    
    input_tokens = counter.count_tokens(prompt, model_name)
    estimated_output_tokens = max_tokens
    
    # Cost rates (approximate)
    rates = {
        "gpt-4": {"input": 0.03, "output": 0.06},
        "gpt-4-1106-preview": {"input": 0.01, "output": 0.03},
        "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002}
    }
    
    model_rates = rates.get(model_name, rates["gpt-4"])
    
    input_cost = (input_tokens / 1000) * model_rates["input"]
    output_cost = (estimated_output_tokens / 1000) * model_rates["output"]
    
    return {
        'input_tokens': input_tokens,
        'estimated_output_tokens': estimated_output_tokens,
        'input_cost': input_cost,
        'estimated_output_cost': output_cost,
        'total_estimated_cost': input_cost + output_cost
    }

if __name__ == "__main__":
    # Test OpenAI client
    async def main():
        success = await test_openai_client()
        print(f"Test result: {'PASSED' if success else 'FAILED'}")
        
        # Test cost estimation
        cost_estimate = await estimate_openai_cost(
            "What are the symptoms of diabetes?",
            max_tokens=500,
            model_name="gpt-4"
        )
        print(f"\nCost estimate: {cost_estimate}")
    
    # Run test
    # asyncio.run(main())
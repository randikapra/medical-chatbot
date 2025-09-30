"""
Google Gemini API Client for Medical Chatbot
Handles Gemini Pro models with safety settings, multimodal support, and medical optimization
"""

import asyncio
import logging
import time
import json
from typing import Dict, List, Optional, Any, Union
import aiohttp
import base64
from datetime import datetime
import backoff

from config import GeminiConfig, settings
from ..utils.logger import get_logger
from ..utils.exceptions import ModelError, RateLimitError

logger = get_logger(__name__)

class GeminiClient:
    """Google Gemini API client with medical optimization"""
    
    def __init__(self, config: GeminiConfig):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        
        # HTTP session
        self.session = None
        
        # API endpoints
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        
        # Performance tracking
        self.total_requests = 0
        self.total_tokens = 0
        self.average_response_time = 0.0
        self.failed_requests = 0
        
        # Request history for rate limiting
        self.request_history = []
        
        self.logger.info(f"Gemini client initialized for {config.name}")
    
    async def initialize(self):
        """Initialize the Gemini client"""
        try:
            # Create HTTP session
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self.session = aiohttp.ClientSession(timeout=timeout)
            
            # Test connection
            await self._test_connection()
            
            self.logger.info("Gemini client initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Gemini client initialization failed: {e}")
            await self.cleanup()
            raise ModelError(f"Gemini initialization failed: {e}")
    
    async def _test_connection(self):
        """Test Gemini API connection"""
        try:
            model_name = self.config.get_model_name()
            url = f"{self.base_url}/{model_name}:generateContent"
            
            test_payload = {
                "contents": [{
                    "parts": [{"text": "Hello"}]
                }],
                "generationConfig": {
                    "maxOutputTokens": 5,
                    "temperature": 0.1
                }
            }
            
            params = {"key": self.config.api_key.get_secret_value()}
            
            async with self.session.post(url, json=test_payload, params=params) as response:
                if response.status == 200:
                    self.logger.info("Gemini API connection test successful")
                else:
                    error_text = await response.text()
                    raise ModelError(f"API test failed: {response.status} - {error_text}")
        
        except Exception as e:
            raise ModelError(f"Connection test failed: {e}")
    
    async def generate(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate response using Gemini API"""
        start_time = time.time()
        
        try:
            # Validate input
            if 'prompt' not in input_data:
                raise ModelError("Prompt is required")
            
            # Check rate limits
            await self._check_rate_limits()
            
            # Prepare request
            payload = await self._prepare_payload(input_data)
            
            # Make API request
            response_data = await self._make_api_request(payload)
            
            # Process response
            result = await self._process_response(response_data, start_time, input_data)
            
            # Update statistics
            self._update_stats(result, True, time.time() - start_time)
            
            # Record request for rate limiting
            self.request_history.append(time.time())
            
            return result
            
        except Exception as e:
            generation_time = time.time() - start_time
            self._update_stats({}, False, generation_time)
            self.logger.error(f"Gemini generation failed: {e}")
            raise ModelError(f"Gemini generation failed: {e}")
    
    async def _check_rate_limits(self):
        """Check and enforce rate limits"""
        current_time = time.time()
        
        # Clean old requests (older than 1 minute)
        self.request_history = [
            t for t in self.request_history 
            if current_time - t < 60
        ]
        
        # Check if we're at the rate limit
        if len(self.request_history) >= self.config.rate_limit.requests_per_minute:
            oldest_request = min(self.request_history)
            wait_time = oldest_request + 60 - current_time
            
            if wait_time > 0:
                self.logger.info(f"Rate limit reached, waiting {wait_time:.2f} seconds")
                await asyncio.sleep(wait_time)
    
    async def _prepare_payload(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare API request payload"""
        # Prepare contents
        contents = await self._prepare_contents(input_data)
        
        # Prepare generation config
        generation_config = {
            "maxOutputTokens": input_data.get('max_tokens', self.config.max_tokens),
            "temperature": input_data.get('temperature', self.config.temperature),
            "topP": input_data.get('top_p', self.config.top_p),
            "topK": input_data.get('top_k', self.config.top_k),
        }
        
        # Add stop sequences if needed
        stop_sequences = self._get_stop_sequences(input_data)
        if stop_sequences:
            generation_config["stopSequences"] = stop_sequences
        
        payload = {
            "contents": contents,
            "generationConfig": generation_config,
            "safetySettings": self._get_safety_settings()
        }
        
        return payload
    
    async def _prepare_contents(self, input_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Prepare contents for Gemini API"""
        contents = []
        
        # Add system instruction if medical context
        if input_data.get('medical_context', False):
            system_instruction = self._get_medical_system_instruction(input_data)
            contents.append({
                "role": "user",
                "parts": [{"text": system_instruction}]
            })
            contents.append({
                "role": "model",
                "parts": [{"text": "I understand. I'll provide accurate medical information with appropriate disclaimers and recommendations to consult healthcare professionals."}]
            })
        
        # Add conversation history
        if 'conversation_history' in input_data:
            history = input_data['conversation_history'][-8:]  # Last 8 messages
            for msg in history:
                role = "user" if msg.get('message_type') == 'user' else "model"
                content = msg.get('content', '')
                if content.strip():
                    contents.append({
                        "role": role,
                        "parts": [{"text": content}]
                    })
        
        # Add knowledge context
        knowledge_context = self._prepare_knowledge_context(input_data)
        if knowledge_context:
            contents.append({
                "role": "user",
                "parts": [{"text": f"Context: {knowledge_context}"}]
            })
            contents.append({
                "role": "model",
                "parts": [{"text": "I'll use this context to provide more accurate information."}]
            })
        
        # Prepare main content (text + images if any)
        main_parts = []
        
        # Add text prompt
        main_parts.append({"text": input_data['prompt']})
        
        # Add images if present (Gemini Pro Vision support)
        if 'images' in input_data and input_data['images']:
            model_name = self.config.get_model_name()
            if 'vision' in model_name.lower():
                for image_data in input_data['images'][:5]:  # Limit to 5 images
                    # Convert image to base64
                    image_b64 = base64.b64encode(image_data).decode('utf-8')
                    main_parts.append({
                        "inlineData": {
                            "mimeType": "image/jpeg",  # Assume JPEG, could be detected
                            "data": image_b64
                        }
                    })
        
        contents.append({
            "role": "user",
            "parts": main_parts
        })
        
        return contents
    
    def _get_medical_system_instruction(self, input_data: Dict[str, Any]) -> str:
        """Get system instruction for medical queries"""
        query_type = input_data.get('query_type', 'general')
        
        base_instruction = (
            "You are a knowledgeable medical AI assistant. Your role is to provide "
            "accurate, evidence-based medical information while always emphasizing "
            "that this information is for educational purposes only and should not "
            "replace professional medical advice, diagnosis, or treatment."
        )
        
        if query_type == 'medical_diagnosis':
            base_instruction += (
                " When discussing potential medical conditions, present information "
                "as educational content and always recommend consulting a healthcare "
                "professional for proper evaluation and diagnosis."
            )
        elif query_type == 'drug_information':
            base_instruction += (
                " When providing medication information, include important safety "
                "considerations, potential side effects, and drug interactions. "
                "Always emphasize consulting healthcare providers before starting, "
                "stopping, or changing medications."
            )
        elif query_type == 'emergency':
            base_instruction += (
                " This appears to be a potential medical emergency. Provide immediate "
                "guidance while strongly recommending seeking emergency medical care "
                "without delay."
            )
        elif query_type == 'image_analysis':
            base_instruction += (
                " When analyzing medical images, provide educational observations "
                "while emphasizing that only qualified healthcare professionals "
                "can make accurate diagnoses from medical imaging."
            )
        
        base_instruction += (
            " Always include appropriate medical disclaimers and cite credible "
            "medical sources when possible. Be thorough but clear in your explanations."
        )
        
        return base_instruction
    
    def _prepare_knowledge_context(self, input_data: Dict[str, Any]) -> Optional[str]:
        """Prepare knowledge context from retrieved information"""
        knowledge = input_data.get('knowledge_context', {})
        
        if not knowledge:
            return None
        
        context_parts = []
        
        # Add vector search results
        if 'vector_results' in knowledge:
            context_parts.append("Medical literature context:")
            for i, result in enumerate(knowledge['vector_results'][:3], 1):
                if 'metadata' in result:
                    metadata = result['metadata']
                    title = metadata.get('title', 'Medical Document')
                    content = metadata.get('chunk_text', '')[:250]
                    source = metadata.get('source', 'Medical Database')
                    
                    context_parts.append(f"{i}. {title} ({source})")
                    if content:
                        context_parts.append(f"   {content}...")
                    context_parts.append("")
        
        # Add web search results
        if 'web_search' in knowledge:
            context_parts.append("Current medical information:")
            for i, result in enumerate(knowledge['web_search'][:2], 1):
                title = result.get('title', 'Web Source')
                snippet = result.get('snippet', '')[:200]
                source = result.get('source', 'Web')
                
                context_parts.append(f"{i}. {title} ({source})")
                if snippet:
                    context_parts.append(f"   {snippet}...")
                context_parts.append("")
        
        return "\n".join(context_parts) if context_parts else None
    
    def _get_stop_sequences(self, input_data: Dict[str, Any]) -> List[str]:
        """Get stop sequences for generation"""
        return [
            "\n\nHuman:",
            "\n\nUser:",
            "\n\n---",
            "Disclaimer:",
            "Note:"
        ]
    
    def _get_safety_settings(self) -> List[Dict[str, str]]:
        """Get safety settings for Gemini"""
        safety_settings = []
        
        for category, threshold in self.config.safety_settings.items():
            safety_settings.append({
                "category": category,
                "threshold": threshold
            })
        
        return safety_settings
    
    @backoff.on_exception(
        backoff.expo,
        (aiohttp.ClientError, asyncio.TimeoutError),
        max_tries=3,
        factor=2
    )
    async def _make_api_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make API request with retries and error handling"""
        try:
            model_name = self.config.get_model_name()
            url = f"{self.base_url}/{model_name}:generateContent"
            params = {"key": self.config.api_key.get_secret_value()}
            
            async with self.session.post(url, json=payload, params=params) as response:
                response_text = await response.text()
                
                if response.status == 200:
                    return json.loads(response_text)
                elif response.status == 429:
                    # Rate limit error
                    self.logger.warning("Gemini rate limit exceeded")
                    await asyncio.sleep(60)  # Wait 1 minute
                    raise RateLimitError("Gemini rate limit exceeded")
                elif response.status in [400, 401, 403]:
                    # Client errors
                    error_data = json.loads(response_text) if response_text else {}
                    error_message = error_data.get('error', {}).get('message', 'API error')
                    raise ModelError(f"Gemini API error {response.status}: {error_message}")
                else:
                    # Server errors
                    raise aiohttp.ClientError(f"HTTP {response.status}: {response_text}")
        
        except json.JSONDecodeError as e:
            raise ModelError(f"Invalid JSON response from Gemini: {e}")
        except asyncio.TimeoutError:
            raise ModelError("Gemini API request timed out")
    
    async def _process_response(
        self, 
        response_data: Dict[str, Any], 
        start_time: float,
        input_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Process API response"""
        try:
            # Extract candidates
            candidates = response_data.get('candidates', [])
            if not candidates:
                raise ModelError("No candidates in Gemini response")
            
            # Get the first candidate
            candidate = candidates[0]
            
            # Check for safety blocks
            finish_reason = candidate.get('finishReason', '')
            if finish_reason == 'SAFETY':
                safety_ratings = candidate.get('safetyRatings', [])
                blocked_categories = [
                    rating.get('category', '') for rating in safety_ratings 
                    if rating.get('blocked', False)
                ]
                raise ModelError(f"Response blocked by safety filters: {blocked_categories}")
            
            # Extract content
            content = candidate.get('content', {})
            parts = content.get('parts', [])
            
            if not parts:
                raise ModelError("No parts in Gemini response")
            
            # Combine text from all parts
            response_text = ""
            for part in parts:
                if 'text' in part:
                    response_text += part['text']
            
            if not response_text.strip():
                raise ModelError("Empty response from Gemini")
            
            # Estimate token usage (Gemini doesn't provide exact counts)
            input_tokens = self._estimate_tokens(input_data.get('prompt', ''))
            output_tokens = self._estimate_tokens(response_text)
            total_tokens = input_tokens + output_tokens
            
            # Calculate metrics
            generation_time = time.time() - start_time
            tokens_per_second = output_tokens / generation_time if generation_time > 0 else 0
            
            return {
                'response': response_text.strip(),
                'tokens_used': total_tokens,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'generation_time': generation_time,
                'tokens_per_second': tokens_per_second,
                'cost': 0.0,  # Gemini pricing varies, would need specific calculation
                'metadata': {
                    'model_name': self.config.get_model_name(),
                    'finish_reason': finish_reason,
                    'safety_ratings': candidate.get('safetyRatings', []),
                    'citation_metadata': candidate.get('citationMetadata', {}),
                    'token_count': candidate.get('tokenCount', 0)
                }
            }
            
        except KeyError as e:
            raise ModelError(f"Missing key in Gemini response: {e}")
        except Exception as e:
            raise ModelError(f"Response processing failed: {e}")
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count for text"""
        # Rough estimation: 1 token ≈ 4 characters for English
        # This is approximate as Gemini uses SentencePiece tokenization
        return max(1, len(text) // 4)
    
    def _update_stats(self, result: Dict[str, Any], success: bool, response_time: float):
        """Update client statistics"""
        self.total_requests += 1
        
        if success:
            self.total_tokens += result.get('tokens_used', 0)
            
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
        """Perform health check on Gemini client"""
        try:
            # Test simple generation
            test_result = await self.generate({
                'prompt': 'Hello, how are you?',
                'max_tokens': 10,
                'temperature': 0.1
            })
            
            success = len(test_result.get('response', '').strip()) > 0
            
            return {
                'status': 'healthy' if success else 'degraded',
                'model_name': self.config.get_model_name(),
                'total_requests': self.total_requests,
                'failed_requests': self.failed_requests,
                'success_rate': (self.total_requests - self.failed_requests) / max(1, self.total_requests),
                'average_response_time': round(self.average_response_time, 3),
                'total_tokens': self.total_tokens,
                'rate_limits': {
                    'requests_per_minute': self.config.rate_limit.requests_per_minute,
                    'requests_per_hour': self.config.rate_limit.requests_per_hour
                },
                'safety_settings': self.config.safety_settings,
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
            'rate_limits': {
                'requests_per_minute': self.config.rate_limit.requests_per_minute,
                'requests_per_hour': self.config.rate_limit.requests_per_hour
            },
            'safety_settings_count': len(self.config.safety_settings),
            'multimodal_support': 'vision' in self.config.get_model_name().lower()
        }
    
    async def cleanup(self):
        """Cleanup client resources"""
        try:
            if self.session and not self.session.closed:
                await self.session.close()
                
            self.logger.info("Gemini client cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Cleanup error: {e}")

# Utility functions
async def create_gemini_client(config: GeminiConfig) -> GeminiClient:
    """Create and initialize Gemini client"""
    client = GeminiClient(config)
    await client.initialize()
    return client

async def test_gemini_client(model_name: str = "gemini_pro") -> bool:
    """Test Gemini client"""
    try:
        from config import get_model_config
        config = get_model_config(model_name)
        
        if not isinstance(config, GeminiConfig):
            print(f"Model {model_name} is not a Gemini model")
            return False
        
        # Check if API key is set
        if not config.api_key.get_secret_value():
            print("Gemini API key not set")
            return False
        
        client = GeminiClient(config)
        await client.initialize()
        
        # Test text generation
        result = await client.generate({
            'prompt': 'What is diabetes? Please provide a brief medical overview.',
            'max_tokens': 150,
            'medical_context': True,
            'query_type': 'medical_diagnosis'
        })
        
        print(f"Test successful!")
        print(f"Response: {result['response'][:200]}...")
        print(f"Tokens used: {result['tokens_used']}")
        print(f"Response time: {result['generation_time']:.2f}s")
        print(f"Safety ratings: {result['metadata'].get('safety_ratings', [])}")
        
        # Test with images if vision model
        if 'vision' in config.get_model_name().lower():
            print("\nTesting vision capabilities...")
            # Create a simple test image (1x1 pixel PNG)
            import base64
            test_image = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChAGA8A0A8A==')
            
            vision_result = await client.generate({
                'prompt': 'What do you see in this image?',
                'images': [test_image],
                'max_tokens': 50,
                'medical_context': True
            })
            
            print(f"Vision test: {vision_result['response'][:100]}...")
        
        await client.cleanup()
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False

async def analyze_medical_image_with_gemini(
    image_data: bytes,
    clinical_question: str,
    model_name: str = "gemini_pro"
) -> Dict[str, Any]:
    """Analyze medical image using Gemini Vision"""
    try:
        from config import get_model_config
        config = get_model_config(model_name)
        
        if not isinstance(config, GeminiConfig):
            raise ModelError(f"Model {model_name} is not a Gemini model")
        
        # Ensure we're using a vision model
        if 'vision' not in config.get_model_name().lower():
            # Switch to vision model
            config.active_variant = 'pro-vision'
        
        client = GeminiClient(config)
        await client.initialize()
        
        # Prepare medical imaging prompt
        medical_prompt = (
            f"As a medical AI assistant, please analyze this medical image and provide "
            f"educational observations related to: {clinical_question}\n\n"
            f"Please note that this analysis is for educational purposes only and should "
            f"not be used for diagnosis. Only qualified healthcare professionals can "
            f"make accurate medical diagnoses from imaging studies.\n\n"
            f"What observations can you make about this image?"
        )
        
        result = await client.generate({
            'prompt': medical_prompt,
            'images': [image_data],
            'max_tokens': 500,
            'temperature': 0.3,
            'medical_context': True,
            'query_type': 'image_analysis'
        })
        
        await client.cleanup()
        return result
        
    except Exception as e:
        raise ModelError(f"Medical image analysis failed: {e}")

if __name__ == "__main__":
    # Test Gemini client
    async def main():
        print("Testing Gemini Pro...")
        success = await test_gemini_client("gemini_pro")
        print(f"Gemini Pro test result: {'PASSED' if success else 'FAILED'}")
        
        # Test vision model if available
        print("\nTesting Gemini Pro Vision...")
        try:
            vision_success = await test_gemini_client("gemini_pro_vision")
            print(f"Gemini Vision test result: {'PASSED' if vision_success else 'FAILED'}")
        except Exception as e:
            print(f"Gemini Vision test failed: {e}")
    
    # Run test
    # asyncio.run(main())
"""
Anthropic Claude API Client for Medical Chatbot
Handles Claude models with safety features, medical optimization, and cost tracking
"""

import asyncio
import logging
import time
import json
from typing import Dict, List, Optional, Any, Union
import aiohttp
from datetime import datetime
import backoff

from config import ClaudeConfig, settings
from ..utils.logger import get_logger
from ..utils.exceptions import ModelError, RateLimitError

logger = get_logger(__name__)

class ClaudeClient:
    """Anthropic Claude API client with medical optimization"""
    
    def __init__(self, config: ClaudeConfig):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        
        # HTTP session
        self.session = None
        
        # API configuration
        self.base_url = "https://api.anthropic.com/v1/messages"
        self.api_version = "2023-06-01"
        
        # Cost tracking (approximate costs per token)
        self.cost_per_token = self._get_cost_rates()
        
        # Performance tracking
        self.total_requests = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.average_response_time = 0.0
        self.failed_requests = 0
        
        # Request history for rate limiting
        self.request_history = []
        
        self.logger.info(f"Claude client initialized for {config.name}")
    
    def _get_cost_rates(self) -> Dict[str, Dict[str, float]]:
        """Get cost rates for different Claude models (per million tokens)"""
        return {
            "claude-3-opus-20240229": {"input": 15.0, "output": 75.0},
            "claude-3-sonnet-20240229": {"input": 3.0, "output": 15.0},
            "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25}
        }
    
    async def initialize(self):
        """Initialize the Claude client"""
        try:
            # Create HTTP session
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self.session = aiohttp.ClientSession(
                timeout=timeout,
                headers={
                    "x-api-key": self.config.api_key.get_secret_value(),
                    "anthropic-version": self.api_version,
                    "content-type": "application/json"
                }
            )
            
            # Test connection
            await self._test_connection()
            
            self.logger.info("Claude client initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Claude client initialization failed: {e}")
            await self.cleanup()
            raise ModelError(f"Claude initialization failed: {e}")
    
    async def _test_connection(self):
        """Test Claude API connection"""
        try:
            test_payload = {
                "model": self.config.get_model_name(),
                "max_tokens": 10,
                "messages": [
                    {"role": "user", "content": "Hello"}
                ]
            }
            
            async with self.session.post(self.base_url, json=test_payload) as response:
                if response.status == 200:
                    self.logger.info("Claude API connection test successful")
                else:
                    error_text = await response.text()
                    raise ModelError(f"API test failed: {response.status} - {error_text}")
        
        except Exception as e:
            raise ModelError(f"Connection test failed: {e}")
    
    async def generate(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate response using Claude API"""
        start_time = time.time()
        
        try:
            # Validate input
            if 'prompt' not in input_data:
                raise ModelError("Prompt is required")
            
            # Check rate limits
            await self._check_rate_limits()
            
            # Prepare request payload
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
            self.logger.error(f"Claude generation failed: {e}")
            raise ModelError(f"Claude generation failed: {e}")
    
    async def _check_rate_limits(self):
        """Check and enforce rate limits"""
        current_time = time.time()
        
        # Clean old requests (older than 1 minute)
        self.request_history = [
            t for t in self.request_history 
            if current_time - t < 60
        ]
        
        # Check if we're at the rate limit
        rate_limit = getattr(self.config, 'rate_limit', None)
        if rate_limit and len(self.request_history) >= rate_limit.requests_per_minute:
            oldest_request = min(self.request_history)
            wait_time = oldest_request + 60 - current_time
            
            if wait_time > 0:
                self.logger.info(f"Rate limit reached, waiting {wait_time:.2f} seconds")
                await asyncio.sleep(wait_time)
    
    async def _prepare_payload(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare API request payload"""
        # Prepare messages
        messages = await self._prepare_messages(input_data)
        
        # Prepare system message if medical context
        system_message = None
        if input_data.get('medical_context', False):
            system_message = self._get_medical_system_message(input_data)
        
        payload = {
            "model": self.config.get_model_name(),
            "max_tokens": input_data.get('max_tokens', self.config.max_tokens_to_sample),
            "temperature": input_data.get('temperature', self.config.temperature),
            "top_p": input_data.get('top_p', self.config.top_p),
            "messages": messages
        }
        
        # Add system message if present
        if system_message:
            payload["system"] = system_message
        
        # Add stop sequences if configured
        if self.config.stop_sequences:
            payload["stop_sequences"] = self.config.stop_sequences
        
        return payload
    
    async def _prepare_messages(self, input_data: Dict[str, Any]) -> List[Dict[str, str]]:
        """Prepare messages for Claude API"""
        messages = []
        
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
            messages.append({
                "role": "user", 
                "content": f"Please use this context to inform your response:\n\n{knowledge_context}"
            })
            messages.append({
                "role": "assistant",
                "content": "I'll use this context to provide more accurate and well-sourced information."
            })
        
        # Add main prompt
        messages.append({"role": "user", "content": input_data['prompt']})
        
        return messages
    
    def _get_medical_system_message(self, input_data: Dict[str, Any]) -> str:
        """Get system message for medical queries"""
        query_type = input_data.get('query_type', 'general')
        
        base_message = (
            "You are Claude, a knowledgeable medical AI assistant created by Anthropic. "
            "Your role is to provide accurate, evidence-based medical information while "
            "always emphasizing that this information is for educational purposes only "
            "and should not replace professional medical advice, diagnosis, or treatment. "
            "You should be thorough, precise, and always recommend consulting qualified "
            "healthcare professionals for medical concerns."
        )
        
        if query_type == 'medical_diagnosis':
            base_message += (
                "\n\nWhen discussing potential medical conditions, present information "
                "as educational content, explain the diagnostic process, and always "
                "emphasize the importance of professional medical evaluation for "
                "accurate diagnosis."
            )
        elif query_type == 'drug_information':
            base_message += (
                "\n\nWhen providing pharmaceutical information, be comprehensive about "
                "mechanisms of action, indications, contraindications, side effects, "
                "and drug interactions. Always emphasize consulting healthcare providers "
                "before starting, stopping, or changing medications."
            )
        elif query_type == 'emergency':
            base_message += (
                "\n\nThis appears to be a potential medical emergency. Provide clear, "
                "actionable guidance while strongly and immediately recommending seeking "
                "emergency medical care. Be direct about the urgency of professional "
                "medical attention."
            )
        elif query_type == 'symptom_inquiry':
            base_message += (
                "\n\nWhen discussing symptoms, explain potential causes while emphasizing "
                "that symptoms can have many different origins and proper evaluation by "
                "healthcare professionals is essential for accurate assessment."
            )
        
        base_message += (
            "\n\nAlways include appropriate medical disclaimers, cite credible medical "
            "sources when possible, and structure your responses clearly with proper "
            "medical terminology explained in understandable terms."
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
            context_parts.append("Medical Literature References:")
            for i, result in enumerate(knowledge['vector_results'][:4], 1):
                if 'metadata' in result:
                    metadata = result['metadata']
                    title = metadata.get('title', 'Medical Document')
                    content = metadata.get('chunk_text', '')[:300]
                    authors = metadata.get('authors', [])
                    source = metadata.get('source', 'Medical Database')
                    publication_date = metadata.get('publication_date', '')
                    
                    context_parts.append(f"\n{i}. {title}")
                    if authors:
                        context_parts.append(f"   Authors: {', '.join(authors[:3])}")
                    if publication_date:
                        context_parts.append(f"   Published: {publication_date}")
                    if source:
                        context_parts.append(f"   Source: {source}")
                    if content:
                        context_parts.append(f"   Content: {content}...")
                    context_parts.append("")
        
        # Add web search results
        if 'web_search' in knowledge:
            context_parts.append("Current Medical Information:")
            for i, result in enumerate(knowledge['web_search'][:3], 1):
                title = result.get('title', 'Web Source')
                snippet = result.get('snippet', '')[:250]
                url = result.get('url', '')
                source = result.get('source', 'Web')
                
                context_parts.append(f"\n{i}. {title}")
                context_parts.append(f"   Source: {source}")
                if snippet:
                    context_parts.append(f"   Summary: {snippet}...")
                if url:
                    context_parts.append(f"   URL: {url}")
                context_parts.append("")
        
        return "\n".join(context_parts) if context_parts else None
    
    @backoff.on_exception(
        backoff.expo,
        (aiohttp.ClientError, asyncio.TimeoutError),
        max_tries=3,
        factor=2
    )
    async def _make_api_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make API request with retries and error handling"""
        try:
            async with self.session.post(self.base_url, json=payload) as response:
                response_text = await response.text()
                
                if response.status == 200:
                    return json.loads(response_text)
                elif response.status == 429:
                    # Rate limit error
                    retry_after = response.headers.get('retry-after', '60')
                    wait_time = int(retry_after)
                    self.logger.warning(f"Claude rate limit exceeded, waiting {wait_time}s")
                    await asyncio.sleep(wait_time)
                    raise RateLimitError("Claude rate limit exceeded")
                elif response.status in [400, 401, 403]:
                    # Client errors
                    try:
                        error_data = json.loads(response_text)
                        error_message = error_data.get('error', {}).get('message', 'API error')
                    except json.JSONDecodeError:
                        error_message = response_text
                    raise ModelError(f"Claude API error {response.status}: {error_message}")
                else:
                    # Server errors
                    raise aiohttp.ClientError(f"HTTP {response.status}: {response_text}")
        
        except json.JSONDecodeError as e:
            raise ModelError(f"Invalid JSON response from Claude: {e}")
        except asyncio.TimeoutError:
            raise ModelError("Claude API request timed out")
    
    async def _process_response(
        self, 
        response_data: Dict[str, Any], 
        start_time: float,
        input_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Process API response"""
        try:
            # Extract content
            content = response_data.get('content', [])
            if not content:
                raise ModelError("No content in Claude response")
            
            # Combine text from all content blocks
            response_text = ""
            for block in content:
                if block.get('type') == 'text':
                    response_text += block.get('text', '')
            
            if not response_text.strip():
                raise ModelError("Empty response from Claude")
            
            # Extract usage information
            usage = response_data.get('usage', {})
            input_tokens = usage.get('input_tokens', 0)
            output_tokens = usage.get('output_tokens', 0)
            
            # Calculate cost
            model_name = self.config.get_model_name()
            cost = self._calculate_cost(model_name, input_tokens, output_tokens)
            
            # Calculate metrics
            generation_time = time.time() - start_time
            tokens_per_second = output_tokens / generation_time if generation_time > 0 else 0
            
            return {
                'response': response_text.strip(),
                'tokens_used': input_tokens + output_tokens,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'generation_time': generation_time,
                'tokens_per_second': tokens_per_second,
                'cost': cost,
                'metadata': {
                    'model_name': model_name,
                    'stop_reason': response_data.get('stop_reason'),
                    'stop_sequence': response_data.get('stop_sequence'),
                    'usage': usage,
                    'id': response_data.get('id'),
                    'role': response_data.get('role')
                }
            }
            
        except KeyError as e:
            raise ModelError(f"Missing key in Claude response: {e}")
        except Exception as e:
            raise ModelError(f"Response processing failed: {e}")
    
    def _calculate_cost(self, model_name: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost based on token usage"""
        try:
            rates = self.cost_per_token.get(model_name, {"input": 0, "output": 0})
            
            input_cost = (input_tokens / 1_000_000) * rates["input"]
            output_cost = (output_tokens / 1_000_000) * rates["output"]
            
            return input_cost + output_cost
        
        except Exception as e:
            self.logger.warning(f"Cost calculation failed: {e}")
            return 0.0
    
    def _update_stats(self, result: Dict[str, Any], success: bool, response_time: float):
        """Update client statistics"""
        self.total_requests += 1
        
        if success:
            self.total_input_tokens += result.get('input_tokens', 0)
            self.total_output_tokens += result.get('output_tokens', 0)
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
        """Perform health check on Claude client"""
        try:
            # Test simple generation
            test_result = await self.generate({
                'prompt': 'Hello Claude, please respond briefly.',
                'max_tokens': 20,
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
                'total_cost': round(self.total_cost, 4),
                'total_input_tokens': self.total_input_tokens,
                'total_output_tokens': self.total_output_tokens,
                'api_version': self.api_version,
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
            'total_input_tokens': self.total_input_tokens,
            'total_output_tokens': self.total_output_tokens,
            'total_tokens': self.total_input_tokens + self.total_output_tokens,
            'total_cost': self.total_cost,
            'average_cost_per_request': self.total_cost / max(1, self.total_requests - self.failed_requests),
            'average_tokens_per_request': (self.total_input_tokens + self.total_output_tokens) / max(1, self.total_requests - self.failed_requests),
            'api_version': self.api_version
        }
    
    async def cleanup(self):
        """Cleanup client resources"""
        try:
            if self.session and not self.session.closed:
                await self.session.close()
                
            self.logger.info("Claude client cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Cleanup error: {e}")

# Utility functions
async def create_claude_client(config: ClaudeConfig) -> ClaudeClient:
    """Create and initialize Claude client"""
    client = ClaudeClient(config)
    await client.initialize()
    return client

async def test_claude_client(model_name: str = "claude_sonnet") -> bool:
    """Test Claude client"""
    try:
        from config import get_model_config
        config = get_model_config(model_name)
        
        if not isinstance(config, ClaudeConfig):
            print(f"Model {model_name} is not a Claude model")
            return False
        
        # Check if API key is set
        if not config.api_key.get_secret_value():
            print("Claude API key not set")
            return False
        
        client = ClaudeClient(config)
        await client.initialize()
        
        # Test basic generation
        result = await client.generate({
            'prompt': 'What is diabetes? Please provide a comprehensive medical overview.',
            'max_tokens': 200,
            'medical_context': True,
            'query_type': 'medical_diagnosis'
        })
        
        print(f"Test successful!")
        print(f"Response: {result['response'][:200]}...")
        print(f"Input tokens: {result['input_tokens']}")
        print(f"Output tokens: {result['output_tokens']}")
        print(f"Total tokens: {result['tokens_used']}")
        print(f"Cost: ${result['cost']:.4f}")
        print(f"Response time: {result['generation_time']:.2f}s")
        print(f"Stop reason: {result['metadata'].get('stop_reason', 'N/A')}")
        
        # Test medical reasoning
        print("\nTesting medical reasoning...")
        reasoning_result = await client.generate({
            'prompt': 'A patient presents with increased thirst, frequent urination, and unexplained weight loss. What are the most likely diagnostic considerations and what tests would you recommend?',
            'max_tokens': 300,
            'temperature': 0.3,
            'medical_context': True,
            'query_type': 'medical_diagnosis'
        })
        
        print(f"Medical reasoning test:")
        print(f"Response: {reasoning_result['response'][:300]}...")
        print(f"Tokens: {reasoning_result['tokens_used']}")
        print(f"Cost: ${reasoning_result['cost']:.4f}")
        
        await client.cleanup()
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False

async def estimate_claude_cost(
    prompt: str,
    max_tokens: int = 2048,
    model_name: str = "claude-3-sonnet-20240229"
) -> Dict[str, float]:
    """Estimate cost for Claude request"""
    # Rough token estimation (Claude uses similar tokenization to GPT)
    input_tokens = len(prompt) // 4  # Approximate
    estimated_output_tokens = max_tokens
    
    # Cost rates per million tokens
    rates = {
        "claude-3-opus-20240229": {"input": 15.0, "output": 75.0},
        "claude-3-sonnet-20240229": {"input": 3.0, "output": 15.0},
        "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25}
    }
    
    model_rates = rates.get(model_name, rates["claude-3-sonnet-20240229"])
    
    input_cost = (input_tokens / 1_000_000) * model_rates["input"]
    output_cost = (estimated_output_tokens / 1_000_000) * model_rates["output"]
    
    return {
        'input_tokens': input_tokens,
        'estimated_output_tokens': estimated_output_tokens,
        'input_cost': input_cost,
        'estimated_output_cost': output_cost,
        'total_estimated_cost': input_cost + output_cost
    }

async def claude_medical_consultation(
    patient_case: str,
    specialty: str = "general",
    model_name: str = "claude_sonnet"
) -> Dict[str, Any]:
    """Use Claude for medical case consultation"""
    try:
        from config import get_model_config
        config = get_model_config(model_name)
        
        if not isinstance(config, ClaudeConfig):
            raise ModelError(f"Model {model_name} is not a Claude model")
        
        client = ClaudeClient(config)
        await client.initialize()
        
        # Prepare specialized medical prompt
        medical_prompt = f"""
As an AI medical assistant with expertise in {specialty} medicine, please analyze this patient case and provide a comprehensive assessment.

Patient Case:
{patient_case}

Please provide:
1. Clinical Assessment: Key findings and clinical significance
2. Differential Diagnosis: Most likely conditions with rationale
3. Recommended Investigations: Appropriate tests and imaging
4. Treatment Considerations: Evidence-based management options
5. Patient Education: Key points for patient discussion
6. Follow-up: Recommended monitoring and next steps

Please ensure your response is evidence-based and includes appropriate medical disclaimers about the need for professional medical evaluation.
"""
        
        result = await client.generate({
            'prompt': medical_prompt,
            'max_tokens': 1500,
            'temperature': 0.2,  # Lower temperature for medical precision
            'medical_context': True,
            'query_type': 'medical_diagnosis',
            'metadata': {
                'specialty': specialty,
                'case_type': 'consultation'
            }
        })
        
        await client.cleanup()
        
        return {
            'consultation': result['response'],
            'specialty': specialty,
            'tokens_used': result['tokens_used'],
            'cost': result['cost'],
            'processing_time': result['generation_time'],
            'model_used': result['metadata']['model_name']
        }
        
    except Exception as e:
        raise ModelError(f"Medical consultation failed: {e}")

async def claude_drug_interaction_check(
    medications: List[str],
    patient_conditions: List[str] = None,
    model_name: str = "claude_sonnet"
) -> Dict[str, Any]:
    """Use Claude to analyze drug interactions"""
    try:
        from config import get_model_config
        config = get_model_config(model_name)
        
        client = ClaudeClient(config)
        await client.initialize()
        
        # Prepare drug interaction prompt
        drug_prompt = f"""
As a clinical pharmacist AI, please analyze the following medication list for potential drug interactions and provide clinical guidance.

Medications:
{chr(10).join(f'• {med}' for med in medications)}

Patient Conditions:
{chr(10).join(f'• {condition}' for condition in (patient_conditions or ['Not specified']))}

Please provide:
1. Drug-Drug Interactions: Identify significant interactions with severity levels
2. Drug-Condition Interactions: Contraindications or cautions based on patient conditions
3. Clinical Significance: Explain the clinical impact of identified interactions
4. Management Recommendations: How to manage or avoid problematic interactions
5. Monitoring Requirements: What parameters need monitoring
6. Patient Counseling Points: Key safety information for the patient

Include appropriate disclaimers about consulting healthcare professionals and pharmacists.
"""
        
        result = await client.generate({
            'prompt': drug_prompt,
            'max_tokens': 1200,
            'temperature': 0.1,  # Very low temperature for drug safety
            'medical_context': True,
            'query_type': 'drug_information'
        })
        
        await client.cleanup()
        
        return {
            'interaction_analysis': result['response'],
            'medications_analyzed': medications,
            'conditions_considered': patient_conditions or [],
            'tokens_used': result['tokens_used'],
            'cost': result['cost'],
            'safety_level': 'high_precision',
            'model_used': result['metadata']['model_name']
        }
        
    except Exception as e:
        raise ModelError(f"Drug interaction analysis failed: {e}")

if __name__ == "__main__":
    # Test Claude client
    async def main():
        print("Testing Claude Sonnet...")
        success = await test_claude_client("claude_sonnet")
        print(f"Claude test result: {'PASSED' if success else 'FAILED'}")
        
        if success:
            print("\nTesting cost estimation...")
            cost_estimate = await estimate_claude_cost(
                "Explain the pathophysiology of Type 2 diabetes mellitus",
                max_tokens=500,
                model_name="claude-3-sonnet-20240229"
            )
            print(f"Cost estimate: {cost_estimate}")
            
            print("\nTesting medical consultation...")
            try:
                consultation = await claude_medical_consultation(
                    patient_case="45-year-old male with chest pain, shortness of breath, and family history of heart disease",
                    specialty="cardiology"
                )
                print(f"Consultation completed: {len(consultation['consultation'])} characters")
                print(f"Cost: ${consultation['cost']:.4f}")
            except Exception as e:
                print(f"Consultation test failed: {e}")
            
            print("\nTesting drug interaction check...")
            try:
                interaction_check = await claude_drug_interaction_check(
                    medications=["warfarin", "aspirin", "simvastatin"],
                    patient_conditions=["atrial fibrillation", "hyperlipidemia"]
                )
                print(f"Drug interaction analysis completed")
                print(f"Cost: ${interaction_check['cost']:.4f}")
            except Exception as e:
                print(f"Drug interaction test failed: {e}")
    
    # Run test
    # asyncio.run(main())
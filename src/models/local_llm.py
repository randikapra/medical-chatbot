"""
Local Llama Model Handler for Medical Chatbot
Handles local Llama models running on T4 GPUs with optimization
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Union
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    GenerationConfig, StoppingCriteria, StoppingCriteriaList
)
from peft import PeftModel
import gc
import psutil
import threading
from concurrent.futures import ThreadPoolExecutor

from config import LocalLlamaConfig, settings
from ..utils.logger import get_logger
from ..utils.exceptions import ModelError
from ..utils.gpu_utils import GPUManager

logger = get_logger(__name__)

class CustomStoppingCriteria(StoppingCriteria):
    """Custom stopping criteria for medical responses"""
    
    def __init__(self, tokenizer, stop_sequences: List[str]):
        self.tokenizer = tokenizer
        self.stop_sequences = stop_sequences
        self.stop_ids = []
        
        for seq in stop_sequences:
            ids = tokenizer.encode(seq, add_special_tokens=False)
            self.stop_ids.append(ids)
    
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        # Check if any stop sequence is generated
        for stop_id_seq in self.stop_ids:
            if len(stop_id_seq) == 0:
                continue
            
            # Check if the last generated tokens match any stop sequence
            if len(input_ids[0]) >= len(stop_id_seq):
                last_tokens = input_ids[0][-len(stop_id_seq):].tolist()
                if last_tokens == stop_id_seq:
                    return True
        
        return False

class LocalLlamaHandler:
    """Handler for local Llama models with medical optimization"""
    
    def __init__(self, config: LocalLlamaConfig):
        self.config = config
        self.logger = get_logger(self.__class__.__name__)
        
        # Model components
        self.model = None
        self.tokenizer = None
        self.generation_config = None
        self.device = None
        self.device_map = None
        
        # Performance tracking
        self.total_requests = 0
        self.total_tokens_generated = 0
        self.average_tokens_per_second = 0.0
        self.last_generation_time = 0.0
        
        # Thread safety
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1)
        
        # GPU management
        self.gpu_manager = GPUManager()
        
        # Medical-specific settings
        self.medical_stop_sequences = [
            "\n\nDisclaimer:",
            "\n\nNote:",
            "\n\nImportant:",
            "I am not a doctor",
            "Consult a healthcare professional"
        ]
        
        self.logger.info(f"Local Llama handler initialized for {config.name}")
    
    async def initialize(self):
        """Initialize the local Llama model"""
        try:
            self.logger.info(f"Initializing Llama model: {self.config.name}")
            
            # Setup device and memory
            await self._setup_device()
            
            # Load tokenizer
            await self._load_tokenizer()
            
            # Load model
            await self._load_model()
            
            # Setup generation config
            self._setup_generation_config()
            
            # Warmup
            await self._warmup_model()
            
            self.logger.info(f"Successfully initialized {self.config.name}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize {self.config.name}: {e}")
            await self.cleanup()
            raise ModelError(f"Model initialization failed: {e}")
    
    async def _setup_device(self):
        """Setup device and memory configuration"""
        try:
            if not torch.cuda.is_available():
                raise ModelError("CUDA is not available")
            
            # Get assigned GPU devices
            gpu_ids = self.config.gpu_config.device_ids
            if not gpu_ids:
                gpu_ids = [0]  # Default to GPU 0
            
            self.device = f"cuda:{gpu_ids[0]}"
            
            # Setup device map for multi-GPU
            if len(gpu_ids) > 1:
                self.device_map = {}
                # Simple strategy: split layers across GPUs
                # This could be optimized based on model architecture
                for i, gpu_id in enumerate(gpu_ids):
                    self.device_map[f"model.layers.{i}"] = f"cuda:{gpu_id}"
            else:
                self.device_map = {"": self.device}
            
            # Set memory fraction
            for gpu_id in gpu_ids:
                if torch.cuda.is_available():
                    torch.cuda.set_per_process_memory_fraction(
                        self.config.gpu_config.memory_fraction, 
                        device=gpu_id
                    )
            
            self.logger.info(f"Device setup: {self.device}, GPUs: {gpu_ids}")
            
        except Exception as e:
            raise ModelError(f"Device setup failed: {e}")
    
    async def _load_tokenizer(self):
        """Load the tokenizer"""
        try:
            tokenizer_path = self.config.tokenizer_path or self.config.get_model_path()
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_path,
                trust_remote_code=True,
                use_fast=True
            )
            
            # Set padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.logger.info(f"Tokenizer loaded from {tokenizer_path}")
            
        except Exception as e:
            raise ModelError(f"Tokenizer loading failed: {e}")
    
    async def _load_model(self):
        """Load the Llama model with optimizations"""
        try:
            model_path = self.config.get_model_path()
            
            # Setup quantization config
            quantization_config = None
            if self.config.load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4"
                )
            elif self.config.load_in_8bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_8bit=True
                )
            
            # Model loading arguments
            model_kwargs = {
                "torch_dtype": torch.float16,
                "device_map": self.device_map,
                "trust_remote_code": True,
                "low_cpu_mem_usage": True
            }
            
            if quantization_config:
                model_kwargs["quantization_config"] = quantization_config
            
            # Load base model
            self.logger.info("Loading base model...")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                **model_kwargs
            )
            
            # Load LoRA adapters if this is a fine-tuned model
            if self.config.fine_tune_enabled and "medical" in self.config.name:
                try:
                    peft_model_path = f"{model_path}/peft_adapter"
                    self.model = PeftModel.from_pretrained(
                        self.model, 
                        peft_model_path,
                        torch_dtype=torch.float16
                    )
                    self.logger.info("Loaded LoRA adapters for fine-tuned model")
                except Exception as e:
                    self.logger.warning(f"Could not load LoRA adapters: {e}")
            
            # Enable Flash Attention if available
            if self.config.use_flash_attention:
                try:
                    self.model = self.model.to_bettertransformer()
                    self.logger.info("Flash Attention enabled")
                except Exception as e:
                    self.logger.warning(f"Flash Attention not available: {e}")
            
            # Set model to evaluation mode
            self.model.eval()
            
            # Enable gradient checkpointing for memory efficiency
            if self.config.gpu_config.gradient_checkpointing:
                self.model.gradient_checkpointing_enable()
            
            self.logger.info(f"Model loaded successfully: {model_path}")
            
        except Exception as e:
            raise ModelError(f"Model loading failed: {e}")
    
    def _setup_generation_config(self):
        """Setup generation configuration"""
        try:
            self.generation_config = GenerationConfig(
                max_new_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                repetition_penalty=self.config.repetition_penalty,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True
            )
            
            self.logger.info("Generation config setup completed")
            
        except Exception as e:
            raise ModelError(f"Generation config setup failed: {e}")
    
    async def _warmup_model(self):
        """Warmup the model with a simple generation"""
        try:
            self.logger.info("Warming up model...")
            
            warmup_prompt = "Hello, I am a medical AI assistant."
            await self._generate_sync(
                prompt=warmup_prompt,
                max_tokens=20,
                temperature=0.1
            )
            
            self.logger.info("Model warmup completed")
            
        except Exception as e:
            self.logger.warning(f"Model warmup failed: {e}")
    
    async def generate(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate response using the local Llama model"""
        start_time = time.time()
        
        try:
            # Validate input
            if 'prompt' not in input_data:
                raise ModelError("Prompt is required")
            
            prompt = input_data['prompt']
            
            # Extract generation parameters
            max_tokens = input_data.get('max_tokens', self.config.max_tokens)
            temperature = input_data.get('temperature', self.config.temperature)
            top_p = input_data.get('top_p', self.config.top_p)
            
            # Add medical context if specified
            if input_data.get('medical_context', False):
                prompt = self._add_medical_context(prompt, input_data)
            
            # Generate response
            response = await self._generate_sync(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p
            )
            
            # Calculate metrics
            generation_time = time.time() - start_time
            input_tokens = len(self.tokenizer.encode(prompt))
            output_tokens = len(self.tokenizer.encode(response))
            
            # Update statistics
            self._update_stats(generation_time, output_tokens)
            
            return {
                'response': response,
                'tokens_used': input_tokens + output_tokens,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'generation_time': generation_time,
                'tokens_per_second': output_tokens / generation_time if generation_time > 0 else 0,
                'cost': 0.0,  # Local models have no API cost
                'metadata': {
                    'model_name': self.config.name,
                    'device': str(self.device),
                    'quantization': '4bit' if self.config.load_in_4bit else ('8bit' if self.config.load_in_8bit else 'none'),
                    'temperature': temperature,
                    'top_p': top_p
                }
            }
            
        except Exception as e:
            generation_time = time.time() - start_time
            self.logger.error(f"Generation failed after {generation_time:.2f}s: {e}")
            raise ModelError(f"Generation failed: {e}")
    
    def _add_medical_context(self, prompt: str, input_data: Dict[str, Any]) -> str:
        """Add medical context and instructions to the prompt"""
        medical_system = (
            "You are a knowledgeable medical AI assistant. Provide accurate, "
            "evidence-based medical information while emphasizing the importance "
            "of consulting healthcare professionals for proper diagnosis and treatment. "
            "Always include appropriate medical disclaimers.\n\n"
        )
        
        # Add conversation history if available
        if 'conversation_history' in input_data:
            history = input_data['conversation_history'][-3:]  # Last 3 exchanges
            if history:
                medical_system += "Recent conversation context:\n"
                for msg in history:
                    role = "Human" if msg.get('message_type') == 'user' else "Assistant"
                    content = msg.get('content', '')[:150]  # Truncate for context
                    medical_system += f"{role}: {content}\n"
                medical_system += "\n"
        
        # Add knowledge context if available
        if 'knowledge_context' in input_data:
            knowledge = input_data['knowledge_context']
            if knowledge.get('vector_results'):
                medical_system += "Relevant medical knowledge:\n"
                for result in knowledge['vector_results'][:2]:  # Top 2 results
                    if 'metadata' in result and 'chunk_text' in result['metadata']:
                        chunk = result['metadata']['chunk_text'][:200]
                        medical_system += f"• {chunk}...\n"
                medical_system += "\n"
        
        return f"{medical_system}Human: {prompt}\n\nAssistant:"
    
    async def _generate_sync(
        self, 
        prompt: str, 
        max_tokens: int, 
        temperature: float,
        top_p: float = None
    ) -> str:
        """Synchronous generation wrapped for async"""
        loop = asyncio.get_event_loop()
        
        # Run generation in thread executor to avoid blocking
        result = await loop.run_in_executor(
            self._executor,
            self._generate_text,
            prompt,
            max_tokens,
            temperature,
            top_p
        )
        
        return result
    
    def _generate_text(
        self, 
        prompt: str, 
        max_tokens: int, 
        temperature: float,
        top_p: float = None
    ) -> str:
        """Actual text generation (runs in thread)"""
        with self._lock:
            try:
                # Tokenize input
                inputs = self.tokenizer(
                    prompt, 
                    return_tensors="pt", 
                    truncation=True,
                    max_length=4096 - max_tokens  # Leave room for generation
                ).to(self.device)
                
                # Setup stopping criteria
                stopping_criteria = StoppingCriteriaList([
                    CustomStoppingCriteria(self.tokenizer, self.medical_stop_sequences)
                ])
                
                # Generate with optimizations
                with torch.inference_mode():
                    # Enable mixed precision if configured
                    if self.config.gpu_config.enable_mixed_precision:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            outputs = self._generate_tokens(
                                inputs, max_tokens, temperature, top_p, stopping_criteria
                            )
                    else:
                        outputs = self._generate_tokens(
                            inputs, max_tokens, temperature, top_p, stopping_criteria
                        )
                
                # Decode response
                generated_tokens = outputs[0][inputs.input_ids.shape[1]:]
                response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                
                # Clean up response
                response = self._clean_response(response)
                
                return response
                
            except torch.cuda.OutOfMemoryError as e:
                self._handle_oom_error()
                raise ModelError(f"GPU out of memory: {e}")
            except Exception as e:
                self.logger.error(f"Text generation error: {e}")
                raise ModelError(f"Generation error: {e}")
    
    def _generate_tokens(
        self, 
        inputs, 
        max_tokens: int, 
        temperature: float,
        top_p: float,
        stopping_criteria
    ):
        """Generate tokens with the model"""
        return self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p or self.config.top_p,
            top_k=self.config.top_k,
            repetition_penalty=self.config.repetition_penalty,
            do_sample=temperature > 0,
            stopping_criteria=stopping_criteria,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True
        )
    
    def _clean_response(self, response: str) -> str:
        """Clean and format the generated response"""
        # Remove common artifacts
        response = response.strip()
        
        # Remove repetitive sequences
        lines = response.split('\n')
        cleaned_lines = []
        seen_lines = set()
        
        for line in lines:
            line = line.strip()
            if line and line not in seen_lines:
                cleaned_lines.append(line)
                seen_lines.add(line)
        
        response = '\n'.join(cleaned_lines)
        
        # Ensure proper sentence endings
        if response and not response.endswith(('.', '!', '?')):
            # Find last complete sentence
            last_period = response.rfind('.')
            if last_period > len(response) * 0.7:  # If period is in last 30%
                response = response[:last_period + 1]
        
        return response
    
    def _handle_oom_error(self):
        """Handle out of memory errors"""
        self.logger.warning("GPU out of memory, attempting cleanup...")
        
        # Clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Force garbage collection
        gc.collect()
        
        # Log memory usage
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
                memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
                self.logger.info(f"GPU {i} - Allocated: {memory_allocated:.2f}GB, Reserved: {memory_reserved:.2f}GB")
    
    def _update_stats(self, generation_time: float, output_tokens: int):
        """Update performance statistics"""
        self.total_requests += 1
        self.total_tokens_generated += output_tokens
        self.last_generation_time = generation_time
        
        # Update average tokens per second
        if generation_time > 0:
            current_tps = output_tokens / generation_time
            if self.average_tokens_per_second == 0:
                self.average_tokens_per_second = current_tps
            else:
                # Exponential moving average
                self.average_tokens_per_second = (
                    0.9 * self.average_tokens_per_second + 0.1 * current_tps
                )
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on the model"""
        try:
            # Check if model is loaded
            if self.model is None or self.tokenizer is None:
                return {
                    'status': 'unhealthy',
                    'reason': 'Model not loaded'
                }
            
            # Check GPU memory
            gpu_status = {}
            if torch.cuda.is_available():
                for gpu_id in self.config.gpu_config.device_ids:
                    memory_allocated = torch.cuda.memory_allocated(gpu_id) / 1024**3
                    memory_total = torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3
                    memory_percent = (memory_allocated / memory_total) * 100
                    
                    gpu_status[f'gpu_{gpu_id}'] = {
                        'memory_used_gb': round(memory_allocated, 2),
                        'memory_total_gb': round(memory_total, 2),
                        'memory_percent': round(memory_percent, 1)
                    }
            
            # Test simple generation
            try:
                test_result = await self._generate_sync(
                    prompt="Test",
                    max_tokens=5,
                    temperature=0.1
                )
                generation_works = len(test_result.strip()) > 0
            except Exception:
                generation_works = False
            
            status = 'healthy' if generation_works else 'degraded'
            
            return {
                'status': status,
                'model_name': self.config.name,
                'device': str(self.device),
                'total_requests': self.total_requests,
                'average_tokens_per_second': round(self.average_tokens_per_second, 2),
                'last_generation_time': round(self.last_generation_time, 3),
                'gpu_status': gpu_status,
                'quantization': '4bit' if self.config.load_in_4bit else ('8bit' if self.config.load_in_8bit else 'none'),
                'generation_test': generation_works
            }
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'reason': str(e)
            }
    
    def get_memory_usage(self) -> Dict[str, Any]:
        """Get detailed memory usage information"""
        memory_info = {}
        
        # GPU memory
        if torch.cuda.is_available():
            for gpu_id in self.config.gpu_config.device_ids:
                memory_info[f'gpu_{gpu_id}'] = {
                    'allocated_gb': torch.cuda.memory_allocated(gpu_id) / 1024**3,
                    'reserved_gb': torch.cuda.memory_reserved(gpu_id) / 1024**3,
                    'max_allocated_gb': torch.cuda.max_memory_allocated(gpu_id) / 1024**3,
                    'max_reserved_gb': torch.cuda.max_memory_reserved(gpu_id) / 1024**3
                }
        
        # System memory
        memory_info['system'] = {
            'used_gb': psutil.virtual_memory().used / 1024**3,
            'available_gb': psutil.virtual_memory().available / 1024**3,
            'percent': psutil.virtual_memory().percent
        }
        
        return memory_info
    
    async def cleanup(self):
        """Cleanup model resources"""
        try:
            self.logger.info(f"Cleaning up model: {self.config.name}")
            
            # Clear model from memory
            if self.model is not None:
                del self.model
                self.model = None
            
            if self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
            
            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Force garbage collection
            gc.collect()
            
            # Shutdown executor
            if self._executor:
                self._executor.shutdown(wait=True)
            
            self.logger.info("Model cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Cleanup error: {e}")

# Utility functions
async def create_local_llama(config: LocalLlamaConfig) -> LocalLlamaHandler:
    """Create and initialize a local Llama handler"""
    handler = LocalLlamaHandler(config)
    await handler.initialize()
    return handler

async def test_local_model(model_name: str = "local_llama_7b") -> bool:
    """Test a local model"""
    try:
        from config import get_model_config
        config = get_model_config(model_name)
        
        if not isinstance(config, LocalLlamaConfig):
            print(f"Model {model_name} is not a local Llama model")
            return False
        
        handler = LocalLlamaHandler(config)
        await handler.initialize()
        
        # Test generation
        result = await handler.generate({
            'prompt': 'What is diabetes?',
            'max_tokens': 100,
            'medical_context': True
        })
        
        print(f"Test successful! Generated {result['output_tokens']} tokens")
        print(f"Response: {result['response'][:200]}...")
        print(f"Tokens/sec: {result['tokens_per_second']:.2f}")
        
        await handler.cleanup()
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False

if __name__ == "__main__":
    # Test local Llama handler
    async def main():
        success = await test_local_model()
        print(f"Test result: {'PASSED' if success else 'FAILED'}")
    
    # Run test
    # asyncio.run(main())
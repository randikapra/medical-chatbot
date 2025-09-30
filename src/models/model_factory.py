"""
Model Factory for Medical Chatbot
Manages model instances, loading, and lifecycle
"""

import asyncio
import logging
from typing import Dict, Optional, Any, Union
import threading
from contextlib import asynccontextmanager

from config import (
    settings, model_config_manager, get_model_config,
    ModelType, LocalLlamaConfig, OpenAIConfig, GeminiConfig, ClaudeConfig
)
from .local_llm import LocalLlamaHandler
from .openai_client import OpenAIClient
from .gemini_client import GeminiClient
from .claude_client import ClaudeClient
from ..utils.logger import get_logger
from ..utils.exceptions import ModelError

logger = get_logger(__name__)

class ModelInstance:
    """Wrapper for model instances with metadata"""
    
    def __init__(self, name: str, instance: Any, model_type: ModelType):
        self.name = name
        self.instance = instance
        self.model_type = model_type
        self.is_loaded = False
        self.is_busy = False
        self.last_used = None
        self.total_requests = 0
        self.failed_requests = 0
        self.average_response_time = 0.0
        self._lock = threading.Lock()
    
    async def generate(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate response using this model instance"""
        with self._lock:
            if self.is_busy:
                raise ModelError(f"Model {self.name} is busy")
            self.is_busy = True
        
        try:
            self.total_requests += 1
            result = await self.instance.generate(input_data)
            return result
        except Exception as e:
            self.failed_requests += 1
            raise ModelError(f"Model {self.name} generation failed: {e}")
        finally:
            with self._lock:
                self.is_busy = False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get model instance statistics"""
        return {
            'name': self.name,
            'model_type': self.model_type.value,
            'is_loaded': self.is_loaded,
            'is_busy': self.is_busy,
            'total_requests': self.total_requests,
            'failed_requests': self.failed_requests,
            'success_rate': (self.total_requests - self.failed_requests) / max(1, self.total_requests),
            'average_response_time': self.average_response_time
        }

class ModelFactory:
    """Factory for creating and managing model instances"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self._instances: Dict[str, ModelInstance] = {}
        self._loading_locks: Dict[str, asyncio.Lock] = {}
        self._shutdown = False
        
        self.logger.info("Model factory initialized")
    
    async def get_model(self, model_name: str) -> Optional[ModelInstance]:
        """Get or create a model instance"""
        try:
            if self._shutdown:
                raise ModelError("Model factory is shutting down")
            
            # Check if already loaded
            if model_name in self._instances:
                instance = self._instances[model_name]
                if instance.is_loaded:
                    return instance
            
            # Get or create loading lock
            if model_name not in self._loading_locks:
                self._loading_locks[model_name] = asyncio.Lock()
            
            # Load model with lock to prevent concurrent loading
            async with self._loading_locks[model_name]:
                # Double-check after acquiring lock
                if model_name in self._instances and self._instances[model_name].is_loaded:
                    return self._instances[model_name]
                
                return await self._load_model(model_name)
        
        except Exception as e:
            self.logger.error(f"Failed to get model {model_name}: {e}")
            return None
    
    async def _load_model(self, model_name: str) -> Optional[ModelInstance]:
        """Load a specific model"""
        try:
            self.logger.info(f"Loading model: {model_name}")
            
            config = get_model_config(model_name)
            if not config:
                raise ModelError(f"No configuration found for model {model_name}")
            
            if not config.enabled:
                raise ModelError(f"Model {model_name} is disabled")
            
            # Create model instance based on type
            if isinstance(config, LocalLlamaConfig):
                instance = await self._create_local_llama(config)
            elif isinstance(config, OpenAIConfig):
                instance = await self._create_openai_client(config)
            elif isinstance(config, GeminiConfig):
                instance = await self._create_gemini_client(config)
            elif isinstance(config, ClaudeConfig):
                instance = await self._create_claude_client(config)
            else:
                raise ModelError(f"Unsupported model type: {config.model_type}")
            
            # Wrap in ModelInstance
            model_instance = ModelInstance(model_name, instance, config.model_type)
            model_instance.is_loaded = True
            
            # Store instance
            self._instances[model_name] = model_instance
            
            self.logger.info(f"Successfully loaded model: {model_name}")
            return model_instance
        
        except Exception as e:
            self.logger.error(f"Failed to load model {model_name}: {e}")
            return None
    
    async def _create_local_llama(self, config: LocalLlamaConfig) -> LocalLlamaHandler:
        """Create local Llama model instance"""
        handler = LocalLlamaHandler(config)
        await handler.initialize()
        return handler
    
    async def _create_openai_client(self, config: OpenAIConfig) -> OpenAIClient:
        """Create OpenAI client instance"""
        client = OpenAIClient(config)
        await client.initialize()
        return client
    
    async def _create_gemini_client(self, config: GeminiConfig) -> GeminiClient:
        """Create Gemini client instance"""
        client = GeminiClient(config)
        await client.initialize()
        return client
    
    async def _create_claude_client(self, config: ClaudeConfig) -> ClaudeClient:
        """Create Claude client instance"""
        client = ClaudeClient(config)
        await client.initialize()
        return client
    
    async def unload_model(self, model_name: str) -> bool:
        """Unload a specific model"""
        try:
            if model_name not in self._instances:
                return True
            
            instance = self._instances[model_name]
            
            # Wait for model to finish current request
            while instance.is_busy:
                await asyncio.sleep(0.1)
            
            # Call cleanup if available
            if hasattr(instance.instance, 'cleanup'):
                await instance.instance.cleanup()
            
            # Remove from instances
            del self._instances[model_name]
            
            # Remove loading lock
            if model_name in self._loading_locks:
                del self._loading_locks[model_name]
            
            self.logger.info(f"Successfully unloaded model: {model_name}")
            return True
        
        except Exception as e:
            self.logger.error(f"Failed to unload model {model_name}: {e}")
            return False
    
    async def reload_model(self, model_name: str) -> bool:
        """Reload a specific model"""
        try:
            await self.unload_model(model_name)
            instance = await self.get_model(model_name)
            return instance is not None
        except Exception as e:
            self.logger.error(f"Failed to reload model {model_name}: {e}")
            return False
    
    def get_loaded_models(self) -> Dict[str, ModelInstance]:
        """Get all loaded models"""
        return {name: instance for name, instance in self._instances.items() if instance.is_loaded}
    
    def get_model_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all models"""
        stats = {}
        for name, instance in self._instances.items():
            stats[name] = instance.get_stats()
        return stats
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on all models"""
        health_status = {
            'overall_status': 'healthy',
            'loaded_models': len(self._instances),
            'models': {}
        }
        
        failed_models = []
        
        for name, instance in self._instances.items():
            try:
                # Simple health check - attempt a minimal generation
                if hasattr(instance.instance, 'health_check'):
                    model_health = await instance.instance.health_check()
                else:
                    # Fallback health check
                    model_health = {
                        'status': 'healthy' if instance.is_loaded and not instance.is_busy else 'degraded',
                        'is_loaded': instance.is_loaded,
                        'is_busy': instance.is_busy
                    }
                
                health_status['models'][name] = model_health
                
                if model_health.get('status') != 'healthy':
                    failed_models.append(name)
            
            except Exception as e:
                health_status['models'][name] = {
                    'status': 'unhealthy',
                    'error': str(e)
                }
                failed_models.append(name)
        
        if failed_models:
            health_status['overall_status'] = 'degraded'
            health_status['failed_models'] = failed_models
        
        return health_status
    
    async def cleanup_idle_models(self, idle_threshold_minutes: int = 30):
        """Cleanup models that have been idle for too long"""
        try:
            import time
            current_time = time.time()
            idle_models = []
            
            for name, instance in self._instances.items():
                if (instance.last_used and 
                    (current_time - instance.last_used) > (idle_threshold_minutes * 60)):
                    idle_models.append(name)
            
            for model_name in idle_models:
                self.logger.info(f"Unloading idle model: {model_name}")
                await self.unload_model(model_name)
            
            if idle_models:
                self.logger.info(f"Cleaned up {len(idle_models)} idle models")
        
        except Exception as e:
            self.logger.error(f"Idle model cleanup failed: {e}")
    
    async def preload_models(self, model_names: List[str] = None):
        """Preload specified models or all enabled models"""
        try:
            if model_names is None:
                # Preload all enabled models
                enabled_models = model_config_manager.get_enabled_models()
                model_names = list(enabled_models.keys())
            
            self.logger.info(f"Preloading {len(model_names)} models...")
            
            # Load models concurrently (but limit concurrency to avoid resource issues)
            semaphore = asyncio.Semaphore(2)  # Limit to 2 concurrent loads
            
            async def load_with_semaphore(model_name):
                async with semaphore:
                    return await self.get_model(model_name)
            
            tasks = [load_with_semaphore(name) for name in model_names]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            successful_loads = 0
            failed_loads = 0
            
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    self.logger.error(f"Failed to preload {model_names[i]}: {result}")
                    failed_loads += 1
                elif result is not None:
                    successful_loads += 1
                else:
                    failed_loads += 1
            
            self.logger.info(f"Preloading completed: {successful_loads} successful, {failed_loads} failed")
        
        except Exception as e:
            self.logger.error(f"Model preloading failed: {e}")
    
    async def close(self):
        """Close model factory and cleanup all resources"""
        try:
            self.logger.info("Shutting down model factory...")
            self._shutdown = True
            
            # Unload all models
            model_names = list(self._instances.keys())
            for model_name in model_names:
                await self.unload_model(model_name)
            
            self._instances.clear()
            self._loading_locks.clear()
            
            self.logger.info("Model factory shutdown completed")
        
        except Exception as e:
            self.logger.error(f"Model factory shutdown error: {e}")

# Global model factory instance
_model_factory = None

async def get_model_factory() -> ModelFactory:
    """Get or create the global model factory instance"""
    global _model_factory
    if _model_factory is None:
        _model_factory = ModelFactory()
    return _model_factory

@asynccontextmanager
async def model_context(model_name: str):
    """Context manager for model usage"""
    factory = await get_model_factory()
    model = await factory.get_model(model_name)
    
    if model is None:
        raise ModelError(f"Failed to load model: {model_name}")
    
    try:
        yield model
    finally:
        # Model cleanup happens automatically
        pass

# Utility functions
async def quick_generate(
    model_name: str, 
    prompt: str, 
    **kwargs
) -> Dict[str, Any]:
    """Quick generation utility"""
    async with model_context(model_name) as model:
        input_data = {
            'prompt': prompt,
            **kwargs
        }
        return await model.generate(input_data)

async def test_model(model_name: str) -> bool:
    """Test if a model is working correctly"""
    try:
        result = await quick_generate(
            model_name=model_name,
            prompt="Hello, how are you?",
            max_tokens=50
        )
        return 'response' in result and len(result['response'].strip()) > 0
    except Exception:
        return False

if __name__ == "__main__":
    # Test model factory
    async def test_factory():
        factory = ModelFactory()
        
        # Test loading a model
        model = await factory.get_model('local_llama_7b')
        if model:
            print(f"Successfully loaded: {model.name}")
        else:
            print("Failed to load model")
        
        # Test health check
        health = await factory.health_check()
        print(f"Health status: {health}")
        
        # Test model stats
        stats = factory.get_model_stats()
        print(f"Model stats: {stats}")
        
        # Cleanup
        await factory.close()
    
    # Run test
    # asyncio.run(test_factory())
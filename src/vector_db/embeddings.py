"""
Medical Embedding Generation for Medical Chatbot
Handles text and medical document embeddings with specialized medical models
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Union, Tuple
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

try:
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    SentenceTransformer = None
    AutoTokenizer = None
    AutoModel = None
    TRANSFORMERS_AVAILABLE = False

from config import (
    settings, get_model_config, EmbeddingConfig,
    model_config_manager
)
from ..utils.logger import get_logger
from ..utils.exceptions import ModelError, ConfigurationError
from ..utils.gpu_utils import GPUManager

logger = get_logger(__name__)

class EmbeddingModel:
    """Wrapper for embedding models with medical optimization"""
    
    def __init__(self, model_name: str, model_path: str, dimension: int):
        self.model_name = model_name
        self.model_path = model_path
        self.dimension = dimension
        self.model = None
        self.tokenizer = None
        self.device = None
        self.is_loaded = False
        
        # Performance tracking
        self.embedding_count = 0
        self.total_processing_time = 0.0
        self.average_processing_time = 0.0
        
        self.logger = get_logger(f"EmbeddingModel.{model_name}")
    
    async def load(self, device: str = "cpu"):
        """Load the embedding model"""
        try:
            if self.is_loaded:
                return
            
            self.logger.info(f"Loading embedding model: {self.model_name}")
            self.device = device
            
            # Load model based on type
            if "sentence-transformers" in self.model_path:
                # Sentence transformer model
                self.model = SentenceTransformer(
                    self.model_path,
                    device=device
                )
            else:
                # Hugging Face transformer model
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModel.from_pretrained(
                    self.model_path,
                    torch_dtype=torch.float16 if device.startswith('cuda') else torch.float32
                )
                self.model.to(device)
                self.model.eval()
            
            self.is_loaded = True
            self.logger.info(f"Successfully loaded {self.model_name} on {device}")
            
        except Exception as e:
            self.logger.error(f"Failed to load {self.model_name}: {e}")
            raise ModelError(f"Embedding model loading failed: {e}")
    
    async def encode_batch(
        self, 
        texts: List[str], 
        batch_size: int = 32,
        normalize: bool = True
    ) -> np.ndarray:
        """Encode a batch of texts to embeddings"""
        if not self.is_loaded:
            raise ModelError(f"Model {self.model_name} not loaded")
        
        start_time = time.time()
        
        try:
            # Clean and prepare texts
            cleaned_texts = [self._clean_text(text) for text in texts]
            
            if hasattr(self.model, 'encode'):
                # Sentence transformer
                embeddings = self.model.encode(
                    cleaned_texts,
                    batch_size=batch_size,
                    normalize_embeddings=normalize,
                    show_progress_bar=False,
                    convert_to_numpy=True
                )
            else:
                # Manual encoding for transformer models
                embeddings = await self._encode_with_transformer(
                    cleaned_texts, batch_size, normalize
                )
            
            # Update performance stats
            processing_time = time.time() - start_time
            self._update_stats(len(texts), processing_time)
            
            self.logger.debug(f"Encoded {len(texts)} texts in {processing_time:.2f}s")
            return embeddings
            
        except Exception as e:
            self.logger.error(f"Batch encoding failed: {e}")
            raise ModelError(f"Embedding generation failed: {e}")
    
    async def encode_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode a single text to embedding"""
        embeddings = await self.encode_batch([text], batch_size=1, normalize=normalize)
        return embeddings[0]
    
    async def _encode_with_transformer(
        self, 
        texts: List[str], 
        batch_size: int,
        normalize: bool
    ) -> np.ndarray:
        """Encode texts using transformer model"""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            # Generate embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                
                # Use CLS token or mean pooling
                if hasattr(outputs, 'pooler_output'):
                    embeddings = outputs.pooler_output
                else:
                    # Mean pooling
                    embeddings = outputs.last_hidden_state.mean(dim=1)
                
                # Normalize if requested
                if normalize:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                
                all_embeddings.append(embeddings.cpu().numpy())
        
        return np.vstack(all_embeddings)
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess text for embedding"""
        if not text:
            return ""
        
        # Basic cleaning
        cleaned = text.strip()
        
        # Remove excessive whitespace
        import re
        cleaned = re.sub(r'\s+', ' ', cleaned)
        
        # Truncate very long texts
        if len(cleaned) > 8000:  # Conservative limit
            cleaned = cleaned[:8000] + "..."
        
        return cleaned
    
    def _update_stats(self, batch_size: int, processing_time: float):
        """Update performance statistics"""
        self.embedding_count += batch_size
        self.total_processing_time += processing_time
        
        if self.embedding_count > 0:
            self.average_processing_time = self.total_processing_time / self.embedding_count
    
    def get_stats(self) -> Dict[str, Any]:
        """Get model statistics"""
        return {
            'model_name': self.model_name,
            'dimension': self.dimension,
            'is_loaded': self.is_loaded,
            'device': self.device,
            'embedding_count': self.embedding_count,
            'total_processing_time': self.total_processing_time,
            'average_processing_time': self.average_processing_time,
            'embeddings_per_second': self.embedding_count / self.total_processing_time if self.total_processing_time > 0 else 0
        }
    
    async def unload(self):
        """Unload the model to free memory"""
        try:
            if self.model is not None:
                del self.model
                self.model = None
            
            if self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            self.is_loaded = False
            self.logger.info(f"Unloaded model: {self.model_name}")
            
        except Exception as e:
            self.logger.error(f"Error unloading model {self.model_name}: {e}")

class EmbeddingGenerator:
    """Main embedding generator with multiple medical models"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.models: Dict[str, EmbeddingModel] = {}
        self.gpu_manager = GPUManager()
        self.initialized = False
        
        # Caching
        self.embedding_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.max_cache_size = 10000
        
        # Threading
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        if not TRANSFORMERS_AVAILABLE:
            raise ConfigurationError(
                "Transformers not available. Install with: pip install transformers sentence-transformers"
            )
    
    async def initialize(self):
        """Initialize embedding models"""
        try:
            if self.initialized:
                return
            
            self.logger.info("Initializing embedding generator...")
            
            # Get embedding configuration
            embedding_configs = model_config_manager.get_enabled_models()
            embedding_config = None
            
            for config in embedding_configs.values():
                if isinstance(config, EmbeddingConfig):
                    embedding_config = config
                    break
            
            if not embedding_config:
                raise ConfigurationError("No embedding configuration found")
            
            # Setup device
            device = await self._setup_device()
            
            # Load medical embedding models
            await self._load_medical_models(embedding_config, device)
            
            self.initialized = True
            self.logger.info("Embedding generator initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize embedding generator: {e}")
            raise ModelError(f"Embedding generator initialization failed: {e}")
    
    async def _setup_device(self) -> str:
        """Setup device for embedding models"""
        try:
            if torch.cuda.is_available() and len(settings.get_cuda_devices()) > 0:
                # Use a GPU for embeddings (preferably not the same as LLMs)
                available_gpus = settings.get_cuda_devices()
                # Use the last GPU for embeddings to avoid conflicts
                embedding_gpu = available_gpus[-1]
                device = f"cuda:{embedding_gpu}"
                
                self.logger.info(f"Using GPU {embedding_gpu} for embeddings")
                return device
            else:
                self.logger.info("Using CPU for embeddings")
                return "cpu"
                
        except Exception as e:
            self.logger.warning(f"GPU setup failed, using CPU: {e}")
            return "cpu"
    
    async def _load_medical_models(self, config: EmbeddingConfig, device: str):
        """Load medical embedding models"""
        try:
            # Load medical models
            for model_key, model_info in config.medical_models.items():
                model_name = f"medical_{model_key}"
                model_path = model_info['name']
                dimension = model_info['dimension']
                
                embedding_model = EmbeddingModel(model_name, model_path, dimension)
                await embedding_model.load(device)
                
                self.models[model_key] = embedding_model
                self.logger.info(f"Loaded medical model: {model_key}")
            
            # Set active model
            active_model = config.active_medical_model
            if active_model not in self.models:
                # Fallback to first available model
                active_model = list(self.models.keys())[0]
                self.logger.warning(f"Active model not found, using {active_model}")
            
            self.active_model = active_model
            self.logger.info(f"Active embedding model: {active_model}")
            
        except Exception as e:
            raise ModelError(f"Failed to load medical models: {e}")
    
    async def generate_embedding(
        self, 
        text: str, 
        model_type: str = "clinical"
    ) -> List[float]:
        """Generate embedding for a single text"""
        try:
            if not self.initialized:
                await self.initialize()
            
            # Check cache first
            if settings.enable_caching:
                cache_key = self._generate_cache_key(text, model_type)
                cached_embedding = self._get_from_cache(cache_key)
                if cached_embedding is not None:
                    self.cache_hits += 1
                    return cached_embedding
                self.cache_misses += 1
            
            # Get appropriate model
            model = self._get_model(model_type)
            if not model:
                raise ModelError(f"Model type '{model_type}' not available")
            
            # Generate embedding
            embedding = await model.encode_single(text, normalize=True)
            embedding_list = embedding.tolist()
            
            # Cache result
            if settings.enable_caching:
                self._add_to_cache(cache_key, embedding_list)
            
            return embedding_list
            
        except Exception as e:
            self.logger.error(f"Embedding generation failed for text: {text[:100]}...")
            raise ModelError(f"Embedding generation failed: {e}")
    
    async def generate_embeddings_batch(
        self, 
        texts: List[str], 
        model_type: str = "clinical",
        batch_size: int = 32
    ) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        try:
            if not self.initialized:
                await self.initialize()
            
            if not texts:
                return []
            
            # Check cache for existing embeddings
            embeddings_map = {}
            texts_to_process = []
            
            if settings.enable_caching:
                for i, text in enumerate(texts):
                    cache_key = self._generate_cache_key(text, model_type)
                    cached_embedding = self._get_from_cache(cache_key)
                    if cached_embedding is not None:
                        embeddings_map[i] = cached_embedding
                        self.cache_hits += 1
                    else:
                        texts_to_process.append((i, text))
                        self.cache_misses += 1
            else:
                texts_to_process = [(i, text) for i, text in enumerate(texts)]
            
            # Process remaining texts
            if texts_to_process:
                # Get appropriate model
                model = self._get_model(model_type)
                if not model:
                    raise ModelError(f"Model type '{model_type}' not available")
                
                # Extract texts to process
                texts_for_model = [text for _, text in texts_to_process]
                
                # Generate embeddings in batches
                new_embeddings = await model.encode_batch(
                    texts_for_model, 
                    batch_size=batch_size, 
                    normalize=True
                )
                
                # Store results and cache
                for (original_index, text), embedding in zip(texts_to_process, new_embeddings):
                    embedding_list = embedding.tolist()
                    embeddings_map[original_index] = embedding_list
                    
                    # Cache result
                    if settings.enable_caching:
                        cache_key = self._generate_cache_key(text, model_type)
                        self._add_to_cache(cache_key, embedding_list)
            
            # Reconstruct embeddings in original order
            result_embeddings = []
            for i in range(len(texts)):
                result_embeddings.append(embeddings_map[i])
            
            self.logger.debug(f"Generated embeddings for {len(texts)} texts using {model_type} model")
            return result_embeddings
            
        except Exception as e:
            self.logger.error(f"Batch embedding generation failed: {e}")
            raise ModelError(f"Batch embedding generation failed: {e}")
    
    def _get_model(self, model_type: str) -> Optional[EmbeddingModel]:
        """Get embedding model by type"""
        # Map model types to actual models
        model_mapping = {
            'clinical': 'clinical',
            'pubmed': 'pubmed',
            'general': 'general',
            'medical': 'clinical'  # Default medical to clinical
        }
        
        mapped_type = model_mapping.get(model_type, 'clinical')
        return self.models.get(mapped_type)
    
    def _generate_cache_key(self, text: str, model_type: str) -> str:
        """Generate cache key for text and model type"""
        cache_data = {
            'text': text.strip(),
            'model_type': model_type
        }
        cache_string = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_string.encode()).hexdigest()
    
    def _get_from_cache(self, cache_key: str) -> Optional[List[float]]:
        """Get embedding from cache"""
        return self.embedding_cache.get(cache_key)
    
    def _add_to_cache(self, cache_key: str, embedding: List[float]):
        """Add embedding to cache"""
        # Clean cache if it's getting too large
        if len(self.embedding_cache) >= self.max_cache_size:
            self._cleanup_cache()
        
        self.embedding_cache[cache_key] = embedding
    
    def _cleanup_cache(self):
        """Remove random 25% of cache entries"""
        if not self.embedding_cache:
            return
        
        import random
        keys_to_remove = random.sample(
            list(self.embedding_cache.keys()), 
            len(self.embedding_cache) // 4
        )
        
        for key in keys_to_remove:
            del self.embedding_cache[key]
    
    def get_embedding_stats(self) -> Dict[str, Any]:
        """Get embedding generation statistics"""
        stats = {
            'initialized': self.initialized,
            'loaded_models': len(self.models),
            'active_model': getattr(self, 'active_model', None),
            'cache_size': len(self.embedding_cache),
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'cache_hit_rate': self.cache_hits / (self.cache_hits + self.cache_misses) if (self.cache_hits + self.cache_misses) > 0 else 0,
            'models': {}
        }
        
        for model_key, model in self.models.items():
            stats['models'][model_key] = model.get_stats()
        
        return stats
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on embedding generator"""
        try:
            health_status = {
                'status': 'healthy',
                'initialized': self.initialized,
                'models_loaded': len(self.models),
                'models_health': {}
            }
            
            # Test each model
            failed_models = []
            for model_key, model in self.models.items():
                try:
                    if model.is_loaded:
                        # Test with simple text
                        test_embedding = await model.encode_single("test medical text")
                        if test_embedding is not None and len(test_embedding) > 0:
                            health_status['models_health'][model_key] = 'healthy'
                        else:
                            health_status['models_health'][model_key] = 'unhealthy'
                            failed_models.append(model_key)
                    else:
                        health_status['models_health'][model_key] = 'not_loaded'
                        failed_models.append(model_key)
                except Exception as e:
                    health_status['models_health'][model_key] = f'error: {str(e)}'
                    failed_models.append(model_key)
            
            if failed_models:
                health_status['status'] = 'degraded'
                health_status['failed_models'] = failed_models
            
            health_status['statistics'] = self.get_embedding_stats()
            return health_status
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'initialized': self.initialized
            }
    
    async def close(self):
        """Close embedding generator and cleanup resources"""
        try:
            # Unload all models
            for model in self.models.values():
                await model.unload()
            
            self.models.clear()
            self.embedding_cache.clear()
            
            # Shutdown executor
            if self.executor:
                self.executor.shutdown(wait=True)
            
            self.initialized = False
            self.logger.info("Embedding generator closed successfully")
            
        except Exception as e:
            self.logger.error(f"Error closing embedding generator: {e}")

# Specialized embedding functions for medical documents
class MedicalDocumentEmbedder:
    """Specialized embedder for medical documents with preprocessing"""
    
    def __init__(self, embedding_generator: EmbeddingGenerator):
        self.embedding_generator = embedding_generator
        self.logger = get_logger(self.__class__.__name__)
        
        # Medical text preprocessing patterns
        self.medical_abbreviations = {
            'bp': 'blood pressure',
            'hr': 'heart rate',
            'rr': 'respiratory rate',
            'temp': 'temperature',
            'wbc': 'white blood cell count',
            'rbc': 'red blood cell count',
            'hgb': 'hemoglobin',
            'hct': 'hematocrit',
            'plt': 'platelet count',
            'bun': 'blood urea nitrogen',
            'cr': 'creatinine',
            'na': 'sodium',
            'k': 'potassium',
            'cl': 'chloride',
            'co2': 'carbon dioxide'
        }
    
    async def embed_medical_document(
        self, 
        document_text: str,
        document_type: str = "general",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> List[Dict[str, Any]]:
        """Embed a medical document with chunking and preprocessing"""
        try:
            # Preprocess the document
            processed_text = self._preprocess_medical_text(document_text)
            
            # Chunk the document
            chunks = self._chunk_document(processed_text, chunk_size, chunk_overlap)
            
            # Select appropriate model based on document type
            model_type = self._select_model_for_document_type(document_type)
            
            # Generate embeddings for chunks
            chunk_texts = [chunk['text'] for chunk in chunks]
            embeddings = await self.embedding_generator.generate_embeddings_batch(
                chunk_texts, model_type=model_type
            )
            
            # Combine chunks with embeddings
            embedded_chunks = []
            for chunk, embedding in zip(chunks, embeddings):
                embedded_chunks.append({
                    'chunk_id': chunk['chunk_id'],
                    'text': chunk['text'],
                    'start_pos': chunk['start_pos'],
                    'end_pos': chunk['end_pos'],
                    'embedding': embedding,
                    'model_type': model_type,
                    'document_type': document_type
                })
            
            self.logger.info(f"Generated {len(embedded_chunks)} embeddings for {document_type} document")
            return embedded_chunks
            
        except Exception as e:
            self.logger.error(f"Medical document embedding failed: {e}")
            return []
    
    def _preprocess_medical_text(self, text: str) -> str:
        """Preprocess medical text for better embeddings"""
        if not text:
            return ""
        
        # Expand medical abbreviations
        processed = text
        for abbrev, expansion in self.medical_abbreviations.items():
            # Use word boundaries to avoid partial matches
            import re
            pattern = r'\b' + re.escape(abbrev.upper()) + r'\b'
            processed = re.sub(pattern, expansion, processed, flags=re.IGNORECASE)
        
        # Normalize medical units
        processed = self._normalize_medical_units(processed)
        
        # Clean excessive whitespace
        processed = re.sub(r'\s+', ' ', processed).strip()
        
        return processed
    
    def _normalize_medical_units(self, text: str) -> str:
        """Normalize medical units and measurements"""
        import re
        
        # Normalize common units
        unit_mappings = {
            r'\bmg/dl\b': 'milligrams per deciliter',
            r'\bmmol/L\b': 'millimoles per liter',
            r'\bmg/L\b': 'milligrams per liter',
            r'\bU/L\b': 'units per liter',
            r'\bmmHg\b': 'millimeters of mercury',
            r'\bbpm\b': 'beats per minute',
            r'\bkg/m2\b': 'kilograms per square meter'
        }
        
        for pattern, replacement in unit_mappings.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def _chunk_document(
        self, 
        text: str, 
        chunk_size: int, 
        chunk_overlap: int
    ) -> List[Dict[str, Any]]:
        """Chunk document into smaller pieces with overlap"""
        if len(text) <= chunk_size:
            return [{
                'chunk_id': 0,
                'text': text,
                'start_pos': 0,
                'end_pos': len(text)
            }]
        
        chunks = []
        chunk_id = 0
        start = 0
        
        while start < len(text):
            end = min(start + chunk_size, len(text))
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence ending within the last 200 characters
                sentence_end = text.rfind('.', start, end)
                if sentence_end > start + chunk_size * 0.7:  # At least 70% of chunk size
                    end = sentence_end + 1
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    'chunk_id': chunk_id,
                    'text': chunk_text,
                    'start_pos': start,
                    'end_pos': end
                })
                chunk_id += 1
            
            # Move start position with overlap
            start = end - chunk_overlap
            if start <= 0:
                start = end
        
        return chunks
    
    def _select_model_for_document_type(self, document_type: str) -> str:
        """Select appropriate embedding model for document type"""
        model_mapping = {
            'research_paper': 'pubmed',
            'clinical_note': 'clinical',
            'drug_information': 'clinical',
            'medical_textbook': 'pubmed',
            'clinical_guideline': 'clinical',
            'general': 'clinical'
        }
        
        return model_mapping.get(document_type, 'clinical')

# Global embedding generator instance
_embedding_generator = None

async def get_embedding_generator() -> EmbeddingGenerator:
    """Get or create global embedding generator instance"""
    global _embedding_generator
    if _embedding_generator is None:
        _embedding_generator = EmbeddingGenerator()
        await _embedding_generator.initialize()
    return _embedding_generator

# Utility functions
async def embed_text(text: str, model_type: str = "clinical") -> List[float]:
    """Quick utility to embed a single text"""
    generator = await get_embedding_generator()
    return await generator.generate_embedding(text, model_type)

async def embed_texts_batch(texts: List[str], model_type: str = "clinical") -> List[List[float]]:
    """Quick utility to embed multiple texts"""
    generator = await get_embedding_generator()
    return await generator.generate_embeddings_batch(texts, model_type)

async def embed_medical_document(
    document_text: str,
    document_type: str = "general"
) -> List[Dict[str, Any]]:
    """Quick utility to embed a medical document"""
    generator = await get_embedding_generator()
    embedder = MedicalDocumentEmbedder(generator)
    return await embedder.embed_medical_document(document_text, document_type)

if __name__ == "__main__":
    # Test embedding generator
    async def test_embeddings():
        print("Testing Medical Embedding Generator...")
        
        try:
            # Initialize generator
            generator = EmbeddingGenerator()
            await generator.initialize()
            
            # Test single embedding
            test_text = "Patient presents with chest pain and shortness of breath"
            embedding = await generator.generate_embedding(test_text, "clinical")
            print(f"Generated embedding with dimension: {len(embedding)}")
            
            # Test batch embedding
            test_texts = [
                "Diabetes mellitus type 2 management",
                "Hypertension treatment guidelines",
                "Cardiac arrhythmia diagnosis"
            ]
            
            batch_embeddings = await generator.generate_embeddings_batch(test_texts, "clinical")
            print(f"Generated {len(batch_embeddings)} batch embeddings")
            
            # Test medical document embedding
            embedder = MedicalDocumentEmbedder(generator)
            doc_text = """
            Patient is a 45-year-old male presenting with chest pain. 
            BP: 140/90 mmHg, HR: 85 bpm, temp: 98.6°F.
            ECG shows ST elevation in leads II, III, aVF.
            Troponin elevated at 15.2 ng/mL.
            """
            
            doc_embeddings = await embedder.embed_medical_document(
                doc_text, "clinical_note"
            )
            print(f"Generated {len(doc_embeddings)} document chunk embeddings")
            
            # Test health check
            health = await generator.health_check()
            print(f"Health status: {health['status']}")
            
            # Get statistics
            stats = generator.get_embedding_stats()
            print(f"Cache hit rate: {stats['cache_hit_rate']:.2%}")
            
            await generator.close()
            print("Test completed successfully")
            
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run test
    # asyncio.run(test_embeddings())
"""
LLM Model configurations for Medical Chatbot
Handles all model-specific parameters, GPU assignments, and chain configurations
"""

from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, validator
from enum import Enum
import torch
from dataclasses import dataclass

class ModelType(str, Enum):
    LOCAL_LLAMA = "local_llama"
    OPENAI_GPT = "openai_gpt"
    GEMINI_PRO = "gemini_pro"
    CLAUDE = "claude"
    EMBEDDING = "embedding"
    VISION = "vision"

class ModelSize(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    XLARGE = "xlarge"

class TaskType(str, Enum):
    GENERAL_QA = "general_qa"
    MEDICAL_DIAGNOSIS = "medical_diagnosis"
    DRUG_INFORMATION = "drug_information"
    IMAGE_ANALYSIS = "image_analysis"
    RESEARCH_SUMMARY = "research_summary"
    EMERGENCY_TRIAGE = "emergency_triage"

@dataclass
class GPUConfig:
    """GPU configuration for model deployment"""
    device_ids: List[int]
    memory_fraction: float = 0.8
    enable_mixed_precision: bool = True
    max_batch_size: int = 8
    gradient_checkpointing: bool = True

class ModelConfig(BaseModel):
    """Base model configuration"""
    
    name: str = Field(..., description="Model name/identifier")
    model_type: ModelType = Field(..., description="Type of model")
    model_size: ModelSize = Field(default=ModelSize.MEDIUM, description="Model size category")
    priority: int = Field(default=1, description="Model priority in chain (1=highest)")
    enabled: bool = Field(default=True, description="Whether model is enabled")
    
    # Model Parameters
    max_tokens: int = Field(default=2048, description="Maximum tokens to generate")
    temperature: float = Field(default=0.7, description="Sampling temperature")
    top_p: float = Field(default=0.9, description="Nucleus sampling parameter")
    top_k: int = Field(default=50, description="Top-k sampling parameter")
    repetition_penalty: float = Field(default=1.1, description="Repetition penalty")
    
    # Performance Settings
    batch_size: int = Field(default=4, description="Batch size for inference")
    max_concurrent_requests: int = Field(default=5, description="Max concurrent requests")
    timeout_seconds: int = Field(default=120, description="Request timeout")
    retry_attempts: int = Field(default=3, description="Retry attempts on failure")
    
    # Task Specialization
    specialized_tasks: List[TaskType] = Field(default_factory=list, description="Tasks this model specializes in")
    confidence_threshold: float = Field(default=0.7, description="Minimum confidence threshold")
    
    # Memory and Caching
    enable_caching: bool = Field(default=True, description="Enable response caching")
    cache_ttl: int = Field(default=3600, description="Cache TTL in seconds")
    memory_efficient: bool = Field(default=True, description="Use memory efficient inference")
    
    @validator('temperature')
    def validate_temperature(cls, v):
        if not 0.0 <= v <= 2.0:
            raise ValueError('Temperature must be between 0.0 and 2.0')
        return v
    
    @validator('top_p')
    def validate_top_p(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Top-p must be between 0.0 and 1.0')
        return v

class LocalLlamaConfig(ModelConfig):
    """Configuration for local Llama models running on T4 GPUs"""
    
    model_type: ModelType = ModelType.LOCAL_LLAMA
    model_path: str = Field(..., description="Path to model files")
    tokenizer_path: Optional[str] = Field(default=None, description="Path to tokenizer files")
    
    # GPU Configuration
    gpu_config: GPUConfig = Field(default_factory=lambda: GPUConfig(device_ids=[0]))
    load_in_4bit: bool = Field(default=True, description="Use 4-bit quantization")
    load_in_8bit: bool = Field(default=False, description="Use 8-bit quantization")
    use_flash_attention: bool = Field(default=True, description="Use flash attention")
    
    # Model Variants
    model_variants: Dict[str, str] = Field(
        default_factory=lambda: {
            "7b": "models/local/llama-2-7b-chat-hf",
            "13b": "models/local/llama-2-13b-chat-hf",
            "medical": "models/fine_tuned/llama-2-7b-medical"
        },
        description="Available model variants"
    )
    active_variant: str = Field(default="7b", description="Currently active variant")
    
    # Fine-tuning Settings
    fine_tune_enabled: bool = Field(default=False, description="Enable fine-tuning")
    lora_rank: int = Field(default=16, description="LoRA rank")
    lora_alpha: int = Field(default=32, description="LoRA alpha")
    lora_dropout: float = Field(default=0.1, description="LoRA dropout")
    
    def get_model_path(self) -> str:
        """Get the path for the active model variant"""
        return self.model_variants.get(self.active_variant, self.model_path)

class OpenAIConfig(ModelConfig):
    """Configuration for OpenAI models"""
    
    model_type: ModelType = ModelType.OPENAI_GPT
    api_key: str = Field(..., description="OpenAI API key")
    organization: Optional[str] = Field(default=None, description="OpenAI organization ID")
    
    # Model Variants
    model_variants: Dict[str, str] = Field(
        default_factory=lambda: {
            "gpt-4": "gpt-4-1106-preview",
            "gpt-3.5": "gpt-3.5-turbo-1106",
            "gpt-4-vision": "gpt-4-vision-preview"
        },
        description="Available OpenAI models"
    )
    active_variant: str = Field(default="gpt-4", description="Currently active variant")
    
    # API Settings
    max_retries: int = Field(default=3, description="Max API retries")
    request_timeout: int = Field(default=60, description="API request timeout")
    rate_limit_rpm: int = Field(default=3500, description="Requests per minute limit")
    rate_limit_tpm: int = Field(default=90000, description="Tokens per minute limit")
    
    def get_model_name(self) -> str:
        """Get the model name for the active variant"""
        return self.model_variants.get(self.active_variant)

class GeminiConfig(ModelConfig):
    """Configuration for Google Gemini models"""
    
    model_type: ModelType = ModelType.GEMINI_PRO
    api_key: str = Field(..., description="Google AI API key")
    
    # Model Variants
    model_variants: Dict[str, str] = Field(
        default_factory=lambda: {
            "pro": "gemini-pro",
            "pro-vision": "gemini-pro-vision",
            "ultra": "gemini-ultra"
        },
        description="Available Gemini models"
    )
    active_variant: str = Field(default="pro", description="Currently active variant")
    
    # Safety Settings
    safety_settings: Dict[str, str] = Field(
        default_factory=lambda: {
            "HARM_CATEGORY_HARASSMENT": "BLOCK_MEDIUM_AND_ABOVE",
            "HARM_CATEGORY_HATE_SPEECH": "BLOCK_MEDIUM_AND_ABOVE",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_MEDIUM_AND_ABOVE",
            "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_MEDIUM_AND_ABOVE",
        },
        description="Safety filter settings"
    )
    
    def get_model_name(self) -> str:
        """Get the model name for the active variant"""
        return self.model_variants.get(self.active_variant)

class ClaudeConfig(ModelConfig):
    """Configuration for Anthropic Claude models"""
    
    model_type: ModelType = ModelType.CLAUDE
    api_key: str = Field(..., description="Anthropic API key")
    
    # Model Variants
    model_variants: Dict[str, str] = Field(
        default_factory=lambda: {
            "sonnet": "claude-3-sonnet-20240229",
            "opus": "claude-3-opus-20240229",
            "haiku": "claude-3-haiku-20240307"
        },
        description="Available Claude models"
    )
    active_variant: str = Field(default="sonnet", description="Currently active variant")
    
    # Claude-specific Settings
    max_tokens_to_sample: int = Field(default=2048, description="Max tokens to sample")
    stop_sequences: List[str] = Field(default_factory=list, description="Stop sequences")
    
    def get_model_name(self) -> str:
        """Get the model name for the active variant"""
        return self.model_variants.get(self.active_variant)

class EmbeddingConfig(ModelConfig):
    """Configuration for embedding models"""
    
    model_type: ModelType = ModelType.EMBEDDING
    model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", description="Embedding model name")
    dimension: int = Field(default=384, description="Embedding dimension")
    
    # Processing Settings
    max_sequence_length: int = Field(default=512, description="Max sequence length")
    normalize_embeddings: bool = Field(default=True, description="Normalize embeddings")
    batch_size: int = Field(default=32, description="Batch size for embedding generation")
    
    # Medical-specific embedding models
    medical_models: Dict[str, Dict[str, Any]] = Field(
        default_factory=lambda: {
            "pubmed": {
                "name": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
                "dimension": 768
            },
            "clinical": {
                "name": "emilyalsentzer/Bio_ClinicalBERT",
                "dimension": 768
            },
            "general": {
                "name": "sentence-transformers/all-MiniLM-L6-v2",
                "dimension": 384
            }
        },
        description="Medical-specific embedding models"
    )
    active_medical_model: str = Field(default="clinical", description="Active medical model")

class VisionConfig(ModelConfig):
    """Configuration for vision/image analysis models"""
    
    model_type: ModelType = ModelType.VISION
    model_name: str = Field(default="microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", description="Vision model name")
    
    # Image Processing
    image_size: int = Field(default=224, description="Input image size")
    max_images: int = Field(default=5, description="Max images per request")
    supported_formats: List[str] = Field(default=["jpg", "jpeg", "png", "dicom"], description="Supported image formats")
    
    # Medical Image Analysis
    medical_modalities: List[str] = Field(
        default=["xray", "ct", "mri", "ultrasound", "pathology", "dermatology"],
        description="Supported medical imaging modalities"
    )

class ChainConfig(BaseModel):
    """Configuration for model chaining"""
    
    name: str = Field(..., description="Chain configuration name")
    enabled: bool = Field(default=True, description="Whether chain is enabled")
    
    # Chain Strategy
    strategy: str = Field(default="consensus", description="Chaining strategy: consensus, sequential, parallel")
    models: List[str] = Field(..., description="List of model names in chain")
    
    # Consensus Settings
    consensus_threshold: float = Field(default=0.6, description="Consensus agreement threshold")
    min_models_for_consensus: int = Field(default=2, description="Minimum models for consensus")
    
    # Fallback Configuration
    enable_fallback: bool = Field(default=True, description="Enable fallback to next model")
    fallback_on_error: bool = Field(default=True, description="Fallback on model errors")
    fallback_on_low_confidence: bool = Field(default=True, description="Fallback on low confidence")
    
    # Task Routing
    task_routing: Dict[TaskType, List[str]] = Field(
        default_factory=dict,
        description="Task-specific model routing"
    )

# Default model configurations
DEFAULT_MODELS = {
    "local_llama_7b": LocalLlamaConfig(
        name="local_llama_7b",
        model_path="models/local/llama-2-7b-chat-hf",
        specialized_tasks=[TaskType.GENERAL_QA, TaskType.RESEARCH_SUMMARY],
        gpu_config=GPUConfig(device_ids=[0], memory_fraction=0.8),
        priority=2
    ),
    
    "local_llama_medical": LocalLlamaConfig(
        name="local_llama_medical",
        model_path="models/fine_tuned/llama-2-7b-medical",
        specialized_tasks=[TaskType.MEDICAL_DIAGNOSIS, TaskType.DRUG_INFORMATION],
        gpu_config=GPUConfig(device_ids=[1], memory_fraction=0.8),
        priority=1,
        active_variant="medical"
    ),
    
    "openai_gpt4": OpenAIConfig(
        name="openai_gpt4",
        api_key="",  # Set via environment variable
        specialized_tasks=[TaskType.GENERAL_QA, TaskType.RESEARCH_SUMMARY],
        priority=3,
        max_tokens=4096,
        temperature=0.3
    ),
    
    "gemini_pro": GeminiConfig(
        name="gemini_pro",
        api_key="",  # Set via environment variable
        specialized_tasks=[TaskType.MEDICAL_DIAGNOSIS, TaskType.RESEARCH_SUMMARY],
        priority=4,
        max_tokens=2048
    ),
    
    "claude_sonnet": ClaudeConfig(
        name="claude_sonnet",
        api_key="",  # Set via environment variable
        specialized_tasks=[TaskType.DRUG_INFORMATION, TaskType.RESEARCH_SUMMARY],
        priority=5,
        max_tokens=2048,
        temperature=0.2
    ),
    
    "embedding_clinical": EmbeddingConfig(
        name="embedding_clinical",
        active_medical_model="clinical",
        batch_size=32,
        max_sequence_length=512
    ),
    
    "vision_medical": VisionConfig(
        name="vision_medical",
        specialized_tasks=[TaskType.IMAGE_ANALYSIS],
        max_images=3,
        image_size=224
    )
}

# Default chain configurations
DEFAULT_CHAINS = {
    "medical_diagnosis": ChainConfig(
        name="medical_diagnosis",
        models=["local_llama_medical", "gemini_pro", "claude_sonnet"],
        strategy="consensus",
        consensus_threshold=0.7,
        task_routing={
            TaskType.MEDICAL_DIAGNOSIS: ["local_llama_medical", "gemini_pro"],
            TaskType.DRUG_INFORMATION: ["claude_sonnet", "local_llama_medical"],
        }
    ),
    
    "general_qa": ChainConfig(
        name="general_qa",
        models=["local_llama_7b", "openai_gpt4"],
        strategy="sequential",
        enable_fallback=True,
        task_routing={
            TaskType.GENERAL_QA: ["local_llama_7b", "openai_gpt4"],
            TaskType.RESEARCH_SUMMARY: ["openai_gpt4", "gemini_pro"],
        }
    ),
    
    "emergency_triage": ChainConfig(
        name="emergency_triage",
        models=["local_llama_medical", "openai_gpt4", "gemini_pro"],
        strategy="parallel",
        consensus_threshold=0.8,
        min_models_for_consensus=3
    )
}

class ModelConfigManager:
    """Manager for model configurations"""
    
    def __init__(self):
        self.models = DEFAULT_MODELS.copy()
        self.chains = DEFAULT_CHAINS.copy()
    
    def get_model_config(self, model_name: str) -> Optional[ModelConfig]:
        """Get configuration for a specific model"""
        return self.models.get(model_name)
    
    def get_chain_config(self, chain_name: str) -> Optional[ChainConfig]:
        """Get configuration for a specific chain"""
        return self.chains.get(chain_name)
    
    def update_model_config(self, model_name: str, **kwargs):
        """Update model configuration"""
        if model_name in self.models:
            for key, value in kwargs.items():
                if hasattr(self.models[model_name], key):
                    setattr(self.models[model_name], key, value)
    
    def add_model_config(self, model_name: str, config: ModelConfig):
        """Add new model configuration"""
        self.models[model_name] = config
    
    def remove_model_config(self, model_name: str):
        """Remove model configuration"""
        if model_name in self.models:
            del self.models[model_name]
    
    def get_models_by_task(self, task_type: TaskType) -> List[ModelConfig]:
        """Get models specialized for a specific task"""
        return [
            config for config in self.models.values()
            if task_type in config.specialized_tasks
        ]
    
    def get_enabled_models(self) -> Dict[str, ModelConfig]:
        """Get all enabled models"""
        return {
            name: config for name, config in self.models.items()
            if config.enabled
        }
    
    def get_gpu_assignments(self) -> Dict[int, List[str]]:
        """Get GPU device assignments for models"""
        assignments = {}
        for name, config in self.models.items():
            if isinstance(config, LocalLlamaConfig):
                for device_id in config.gpu_config.device_ids:
                    if device_id not in assignments:
                        assignments[device_id] = []
                    assignments[device_id].append(name)
        return assignments

# Global model config manager
model_config_manager = ModelConfigManager()

def get_model_config(model_name: str) -> Optional[ModelConfig]:
    """Get model configuration"""
    return model_config_manager.get_model_config(model_name)

def get_chain_config(chain_name: str) -> Optional[ChainConfig]:
    """Get chain configuration"""
    return model_config_manager.get_chain_config(chain_name)

if __name__ == "__main__":
    # Print all model configurations
    print("Model Configurations:")
    for name, config in DEFAULT_MODELS.items():
        print(f"\n{name}:")
        print(f"  Type: {config.model_type}")
        print(f"  Priority: {config.priority}")
        print(f"  Tasks: {config.specialized_tasks}")
    
    print("\n\nChain Configurations:")
    for name, config in DEFAULT_CHAINS.items():
        print(f"\n{name}:")
        print(f"  Models: {config.models}")
        print(f"  Strategy: {config.strategy}")
        print(f"  Task Routing: {config.task_routing}")
"""
Configuration module for Medical Chatbot
Provides centralized access to all configuration settings
"""

from .settings import (
    Settings,
    Environment,
    DeploymentStrategy,
    LogLevel,
    settings,
    get_settings,
    update_settings,
    reset_settings,
    apply_environment_config,
    setup_logging
)

from .model_configs import (
    ModelType,
    ModelSize,
    TaskType,
    ModelConfig,
    LocalLlamaConfig,
    OpenAIConfig,
    GeminiConfig,
    ClaudeConfig,
    EmbeddingConfig,
    VisionConfig,
    ChainConfig,
    GPUConfig,
    ModelConfigManager,
    model_config_manager,
    get_model_config,
    get_chain_config,
    DEFAULT_MODELS,
    DEFAULT_CHAINS
)

from .pinecone_config import (
    IndexType,
    MetricType,
    PodType,
    IndexConfig,
    MetadataSchema,
    SearchConfig,
    PineconeConfig,
    PineconeManager,
    pinecone_manager,
    get_index_config,
    get_search_config,
    create_metadata_schema,
    DEFAULT_INDEXES,
    SEARCH_CONFIGS
)

from .api_configs import (
    SearchProvider,
    MedicalDatabase,
    APIStatus,
    RateLimitConfig,
    RetryConfig,
    SearchAPIConfig,
    GoogleSearchConfig,
    BingSearchConfig,
    DuckDuckGoConfig,
    MedicalAPIConfig,
    PubMedConfig,
    ClinicalTrialsConfig,
    DrugBankConfig,
    ExternalServiceConfig,
    APIHealthCheck,
    APIMonitoring,
    APIConfigManager,
    api_config_manager,
    get_search_api_config,
    get_medical_api_config,
    get_enabled_search_apis,
    get_enabled_medical_apis,
    select_search_api_for_query,
    select_medical_api_for_query,
    DEFAULT_SEARCH_APIS,
    DEFAULT_MEDICAL_APIS
)

import logging
import os
from typing import Dict, Any, Optional

# Initialize logger
logger = logging.getLogger(__name__)

def initialize_configurations():
    """Initialize all configuration components"""
    try:
        logger.info("Initializing Medical Chatbot configurations...")
        
        # Apply environment-specific settings
        apply_environment_config()
        
        # Setup logging
        setup_logging()
        
        # Validate configurations
        validation_results = validate_all_configurations()
        
        if not all(validation_results.values()):
            logger.warning("Some configuration validations failed:")
            for config_name, is_valid in validation_results.items():
                if not is_valid:
                    logger.warning(f"  - {config_name}: Failed validation")
        
        logger.info("Configuration initialization completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize configurations: {e}")
        return False

def validate_all_configurations() -> Dict[str, bool]:
    """Validate all configuration components"""
    validation_results = {}
    
    try:
        # Validate basic settings
        validation_results["settings"] = validate_basic_settings()
        
        # Validate model configurations
        validation_results["models"] = validate_model_configurations()
        
        # Validate Pinecone configurations
        validation_results["pinecone"] = validate_pinecone_configurations()
        
        # Validate API configurations
        validation_results["apis"] = validate_api_configurations()
        
        # Validate GPU configurations
        validation_results["gpu"] = validate_gpu_configurations()
        
        # Validate file paths
        validation_results["paths"] = validate_file_paths()
        
    except Exception as e:
        logger.error(f"Configuration validation error: {e}")
        validation_results["validation_error"] = False
    
    return validation_results

def validate_basic_settings() -> bool:
    """Validate basic application settings"""
    try:
        # Check required directories exist
        settings.create_directories()
        
        # Validate port number
        if not (1 <= settings.port <= 65535):
            logger.error(f"Invalid port number: {settings.port}")
            return False
        
        # Validate GPU configuration
        if settings.cuda_visible_devices:
            gpu_ids = settings.get_cuda_devices()
            if not all(isinstance(gpu_id, int) and gpu_id >= 0 for gpu_id in gpu_ids):
                logger.error(f"Invalid GPU device IDs: {settings.cuda_visible_devices}")
                return False
        
        # Validate memory settings
        if not (0.1 <= settings.gpu_memory_fraction <= 1.0):
            logger.error(f"Invalid GPU memory fraction: {settings.gpu_memory_fraction}")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"Basic settings validation failed: {e}")
        return False

def validate_model_configurations() -> bool:
    """Validate model configurations"""
    try:
        enabled_models = model_config_manager.get_enabled_models()
        
        if not enabled_models:
            logger.warning("No models are enabled")
            return False
        
        # Check for at least one local model and one API model
        has_local_model = any(
            isinstance(config, LocalLlamaConfig) 
            for config in enabled_models.values()
        )
        has_api_model = any(
            config.model_type in [ModelType.OPENAI_GPT, ModelType.GEMINI_PRO, ModelType.CLAUDE]
            for config in enabled_models.values()
        )
        
        if not has_local_model:
            logger.warning("No local models configured")
        
        if not has_api_model:
            logger.warning("No API models configured")
        
        # Validate GPU assignments for local models
        gpu_assignments = model_config_manager.get_gpu_assignments()
        available_gpus = settings.get_cuda_devices()
        
        for gpu_id in gpu_assignments.keys():
            if gpu_id not in available_gpus:
                logger.error(f"Model assigned to unavailable GPU {gpu_id}")
                return False
        
        # Check for model path existence for local models
        for name, config in enabled_models.items():
            if isinstance(config, LocalLlamaConfig):
                model_path = config.get_model_path()
                if not os.path.exists(model_path) and not model_path.startswith("models/"):
                    logger.warning(f"Model path does not exist: {model_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Model configuration validation failed: {e}")
        return False

def validate_pinecone_configurations() -> bool:
    """Validate Pinecone configurations"""
    try:
        # Check if API key is set
        if not pinecone_manager.config.api_key:
            logger.warning("Pinecone API key not set")
            return False
        
        if not pinecone_manager.config.environment:
            logger.warning("Pinecone environment not set")
            return False
        
        # Validate index configurations
        for index_type, config in pinecone_manager.indexes.items():
            # Check dimension validity
            if config.dimension <= 0 or config.dimension > 20000:
                logger.error(f"Invalid dimension for {index_type}: {config.dimension}")
                return False
            
            # Check metadata configuration
            if not config.metadata_config:
                logger.warning(f"No metadata configuration for {index_type}")
        
        return True
        
    except Exception as e:
        logger.error(f"Pinecone configuration validation failed: {e}")
        return False

def validate_api_configurations() -> bool:
    """Validate API configurations"""
    try:
        api_validation = api_config_manager.validate_api_keys()
        
        # Check if at least one search API is configured
        enabled_search = api_config_manager.get_enabled_search_apis()
        if not enabled_search:
            logger.warning("No search APIs are enabled")
        
        # Check if at least one medical API is configured
        enabled_medical = api_config_manager.get_enabled_medical_apis()
        if not enabled_medical:
            logger.warning("No medical APIs are enabled")
        
        # Log API key validation results
        missing_keys = [api for api, valid in api_validation.items() if not valid]
        if missing_keys:
            logger.warning(f"Missing API keys for: {', '.join(missing_keys)}")
        
        return len(enabled_search) > 0 or len(enabled_medical) > 0
        
    except Exception as e:
        logger.error(f"API configuration validation failed: {e}")
        return False

def validate_gpu_configurations() -> bool:
    """Validate GPU configurations"""
    try:
        import torch
        
        # Check if CUDA is available
        if not torch.cuda.is_available():
            logger.warning("CUDA is not available")
            return False
        
        # Check available GPU count
        available_gpus = torch.cuda.device_count()
        configured_gpus = settings.get_cuda_devices()
        
        if max(configured_gpus) >= available_gpus:
            logger.error(f"Configured GPU IDs exceed available GPUs. Available: {available_gpus}, Configured: {configured_gpus}")
            return False
        
        # Check GPU memory
        for gpu_id in configured_gpus:
            props = torch.cuda.get_device_properties(gpu_id)
            total_memory = props.total_memory / (1024**3)  # Convert to GB
            logger.info(f"GPU {gpu_id}: {props.name}, Memory: {total_memory:.1f}GB")
            
            if total_memory < 4.0:  # Minimum 4GB for T4
                logger.warning(f"GPU {gpu_id} has limited memory: {total_memory:.1f}GB")
        
        return True
        
    except ImportError:
        logger.warning("PyTorch not available for GPU validation")
        return False
    except Exception as e:
        logger.error(f"GPU validation failed: {e}")
        return False

def validate_file_paths() -> bool:
    """Validate important file paths and directories"""
    try:
        # Check base directories
        base_dirs = [
            settings.logs_dir,
            settings.models_dir,
            settings.datasets_dir
        ]
        
        for directory in base_dirs:
            if not directory.exists():
                logger.info(f"Creating directory: {directory}")
                directory.mkdir(parents=True, exist_ok=True)
        
        # Check write permissions
        test_file = settings.logs_dir / "test_write.tmp"
        try:
            test_file.touch()
            test_file.unlink()
        except Exception:
            logger.error(f"No write permission for logs directory: {settings.logs_dir}")
            return False
        
        return True
        
    except Exception as e:
        logger.error(f"File path validation failed: {e}")
        return False

def get_configuration_summary() -> Dict[str, Any]:
    """Get a summary of all configurations"""
    return {
        "application": {
            "name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment.value,
            "debug_mode": settings.debug_mode
        },
        "server": {
            "host": settings.host,
            "port": settings.port,
            "workers": settings.workers
        },
        "models": {
            "enabled_count": len(model_config_manager.get_enabled_models()),
            "local_models": len([
                m for m in model_config_manager.get_enabled_models().values()
                if isinstance(m, LocalLlamaConfig)
            ]),
            "api_models": len([
                m for m in model_config_manager.get_enabled_models().values()
                if m.model_type in [ModelType.OPENAI_GPT, ModelType.GEMINI_PRO, ModelType.CLAUDE]
            ])
        },
        "pinecone": {
            "environment": pinecone_manager.config.environment,
            "indexes_configured": len(pinecone_manager.indexes)
        },
        "apis": {
            "search_apis": len(api_config_manager.get_enabled_search_apis()),
            "medical_apis": len(api_config_manager.get_enabled_medical_apis())
        },
        "gpu": {
            "devices": settings.get_cuda_devices(),
            "memory_fraction": settings.gpu_memory_fraction,
            "mixed_precision": settings.enable_mixed_precision
        },
        "features": {
            "web_search": settings.enable_web_search,
            "image_processing": settings.enable_image_processing,
            "memory": settings.enable_memory,
            "model_chaining": settings.enable_model_chaining,
            "fine_tuning": settings.enable_fine_tuning,
            "caching": settings.enable_caching
        }
    }

def print_configuration_summary():
    """Print a formatted configuration summary"""
    summary = get_configuration_summary()
    
    print("\n" + "="*60)
    print("MEDICAL CHATBOT CONFIGURATION SUMMARY")
    print("="*60)
    
    print(f"\nApplication:")
    print(f"  Name: {summary['application']['name']}")
    print(f"  Version: {summary['application']['version']}")
    print(f"  Environment: {summary['application']['environment']}")
    print(f"  Debug Mode: {summary['application']['debug_mode']}")
    
    print(f"\nServer:")
    print(f"  Host: {summary['server']['host']}")
    print(f"  Port: {summary['server']['port']}")
    print(f"  Workers: {summary['server']['workers']}")
    
    print(f"\nModels:")
    print(f"  Enabled: {summary['models']['enabled_count']}")
    print(f"  Local Models: {summary['models']['local_models']}")
    print(f"  API Models: {summary['models']['api_models']}")
    
    print(f"\nPinecone:")
    print(f"  Environment: {summary['pinecone']['environment']}")
    print(f"  Indexes: {summary['pinecone']['indexes_configured']}")
    
    print(f"\nAPIs:")
    print(f"  Search APIs: {summary['apis']['search_apis']}")
    print(f"  Medical APIs: {summary['apis']['medical_apis']}")
    
    print(f"\nGPU Configuration:")
    print(f"  Devices: {summary['gpu']['devices']}")
    print(f"  Memory Fraction: {summary['gpu']['memory_fraction']}")
    print(f"  Mixed Precision: {summary['gpu']['mixed_precision']}")
    
    print(f"\nEnabled Features:")
    for feature, enabled in summary['features'].items():
        status = "✓" if enabled else "✗"
        print(f"  {feature.replace('_', ' ').title()}: {status}")
    
    print("\n" + "="*60)

# Configuration validation and environment setup
def setup_environment():
    """Setup the complete environment for the medical chatbot"""
    try:
        logger.info("Setting up Medical Chatbot environment...")
        
        # Initialize configurations
        if not initialize_configurations():
            raise RuntimeError("Configuration initialization failed")
        
        # Print configuration summary if in debug mode
        if settings.debug_mode:
            print_configuration_summary()
        
        # Validate all configurations
        validation_results = validate_all_configurations()
        failed_validations = [
            name for name, result in validation_results.items() 
            if not result
        ]
        
        if failed_validations:
            logger.warning(f"Failed validations: {failed_validations}")
            if settings.is_production:
                raise RuntimeError("Critical configuration validation failed in production")
        
        logger.info("Environment setup completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"Environment setup failed: {e}")
        return False

# Auto-initialize configurations when module is imported
if not initialize_configurations():
    logger.error("Failed to initialize configurations during import")

# Export main configuration objects for easy access
__all__ = [
    # Settings
    'settings', 'get_settings', 'update_settings', 'Environment', 'DeploymentStrategy',
    
    # Model configurations
    'model_config_manager', 'get_model_config', 'get_chain_config',
    'ModelType', 'TaskType', 'ModelConfig', 'LocalLlamaConfig', 'OpenAIConfig',
    'GeminiConfig', 'ClaudeConfig', 'EmbeddingConfig', 'VisionConfig', 'ChainConfig',
    
    # Pinecone configurations
    'pinecone_manager', 'get_index_config', 'get_search_config',
    'IndexType', 'MetricType', 'IndexConfig', 'SearchConfig', 'MetadataSchema',
    
    # API configurations
    'api_config_manager', 'get_search_api_config', 'get_medical_api_config',
    'SearchProvider', 'MedicalDatabase', 'SearchAPIConfig', 'MedicalAPIConfig',
    
    # Utility functions
    'initialize_configurations', 'validate_all_configurations',
    'get_configuration_summary', 'print_configuration_summary', 'setup_environment'
]
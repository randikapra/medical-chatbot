"""
Utilities module for Medical Chatbot
Provides logging, validation, GPU management, and other utility functions
"""

from .logger import get_logger, setup_logging
from .validators import (
    validate_input, sanitize_input, validate_email, validate_user_id,
    validate_session_id, validate_file, validate_filename, get_file_type,
    validate_medical_content, sanitize_medical_query
)
from .gpu_utils import (
    GPUManager, gpu_manager, get_gpu_status, monitor_gpu_health,
    optimize_gpu_memory, allocate_gpu_for_model, deallocate_gpu_for_model,
    GPUContext, check_gpu_compatibility
)
from .exceptions import (
    ChatbotError, ModelError, RateLimitError, FileProcessingError,
    RetrievalError, ChainError, MemoryError
)
from .version_control import (
    VersionManager, version_manager, VersionType, ComponentType, VersionInfo,
    create_model_version, create_config_version, rollback_model,
    get_latest_model_version, list_model_versions
)

__all__ = [
    # Logging
    'get_logger',
    'setup_logging',
    
    # Validators
    'validate_input',
    'sanitize_input', 
    'validate_email',
    'validate_user_id',
    'validate_session_id',
    'validate_file',
    'validate_filename',
    'get_file_type',
    'validate_medical_content',
    'sanitize_medical_query',
    
    # GPU Management
    'GPUManager',
    'gpu_manager',
    'get_gpu_status',
    'monitor_gpu_health',
    'optimize_gpu_memory',
    'allocate_gpu_for_model',
    'deallocate_gpu_for_model',
    'GPUContext',
    'check_gpu_compatibility',
    
    # Exceptions
    'ChatbotError',
    'ModelError',
    'RateLimitError',
    'FileProcessingError',
    'RetrievalError',
    'ChainError',
    'MemoryError',

    # Version Control
    'VersionManager',
    'version_manager', 
    'VersionType',
    'ComponentType',
    'VersionInfo',
    'create_model_version',
    'create_config_version',
    'rollback_model',
    'get_latest_model_version',
    'list_model_versions'
]
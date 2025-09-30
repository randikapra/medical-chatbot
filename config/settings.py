"""
Central configuration management for Medical Chatbot
Handles environment variables, deployment settings, and feature flags
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from pydantic import BaseSettings, Field, validator
from enum import Enum
import logging

class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging" 
    PRODUCTION = "production"

class DeploymentStrategy(str, Enum):
    LOCAL = "local"
    DOCKER = "docker"
    KUBERNETES = "kubernetes"
    CLOUD = "cloud"

class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

class Settings(BaseSettings):
    """Main application settings"""
    
    # Application Settings
    app_name: str = Field(default="Medical Chatbot", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    environment: Environment = Field(default=Environment.DEVELOPMENT, description="Runtime environment")
    deployment_strategy: DeploymentStrategy = Field(default=DeploymentStrategy.LOCAL, description="Deployment strategy")
    debug_mode: bool = Field(default=True, description="Enable debug mode")
    
    # Server Configuration
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port")
    reload: bool = Field(default=True, description="Auto-reload on changes")
    workers: int = Field(default=1, description="Number of worker processes")
    
    # Security Settings
    secret_key: str = Field(default="your-secret-key-change-this", description="JWT secret key")
    access_token_expire_minutes: int = Field(default=30, description="Access token expiration")
    cors_origins: List[str] = Field(default=["*"], description="CORS allowed origins")
    max_upload_size: int = Field(default=100 * 1024 * 1024, description="Max file upload size (100MB)")
    
    # Database Settings
    database_url: Optional[str] = Field(default=None, description="Database connection URL")
    redis_url: str = Field(default="redis://localhost:6379", description="Redis connection URL")
    
    # GPU Configuration
    cuda_visible_devices: str = Field(default="0,1", description="GPU devices for T4s")
    gpu_memory_fraction: float = Field(default=0.9, description="GPU memory utilization")
    enable_mixed_precision: bool = Field(default=True, description="Enable mixed precision training")
    
    # Logging Configuration
    log_level: LogLevel = Field(default=LogLevel.INFO, description="Logging level")
    log_file: str = Field(default="logs/application.log", description="Log file path")
    log_max_size: int = Field(default=10 * 1024 * 1024, description="Max log file size")
    log_backup_count: int = Field(default=5, description="Log backup count")
    
    # Feature Flags
    enable_web_search: bool = Field(default=True, description="Enable web search fallback")
    enable_image_processing: bool = Field(default=True, description="Enable image analysis")
    enable_memory: bool = Field(default=True, description="Enable conversation memory")
    enable_model_chaining: bool = Field(default=True, description="Enable multi-model chaining")
    enable_fine_tuning: bool = Field(default=False, description="Enable model fine-tuning")
    enable_caching: bool = Field(default=True, description="Enable response caching")
    
    # Performance Settings
    max_concurrent_requests: int = Field(default=10, description="Max concurrent requests")
    request_timeout: int = Field(default=300, description="Request timeout in seconds")
    embedding_batch_size: int = Field(default=32, description="Batch size for embeddings")
    max_tokens_per_request: int = Field(default=4000, description="Max tokens per request")
    
    # Memory Management
    conversation_memory_limit: int = Field(default=50, description="Max conversation history")
    cache_ttl: int = Field(default=3600, description="Cache TTL in seconds")
    session_timeout: int = Field(default=1800, description="Session timeout in seconds")
    
    # Model Versioning
    model_version_strategy: str = Field(default="semantic", description="Version strategy: semantic|timestamp")
    auto_model_update: bool = Field(default=False, description="Auto-update models")
    model_rollback_enabled: bool = Field(default=True, description="Enable model rollback")
    
    # Data Processing
    chunk_size: int = Field(default=1000, description="Text chunk size for processing")
    chunk_overlap: int = Field(default=200, description="Text chunk overlap")
    max_file_size: int = Field(default=50 * 1024 * 1024, description="Max file size for processing")
    supported_file_types: List[str] = Field(
        default=["pdf", "txt", "docx", "md", "jpg", "jpeg", "png", "dicom"],
        description="Supported file types"
    )
    
    # API Rate Limiting
    rate_limit_per_minute: int = Field(default=60, description="API calls per minute per user")
    rate_limit_burst: int = Field(default=10, description="Burst rate limit")
    
    @validator('cors_origins', pre=True)
    def parse_cors_origins(cls, v):
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(',')]
        return v
    
    @validator('supported_file_types', pre=True)
    def parse_supported_file_types(cls, v):
        if isinstance(v, str):
            return [file_type.strip() for file_type in v.split(',')]
        return v
    
    @property
    def is_production(self) -> bool:
        return self.environment == Environment.PRODUCTION
    
    @property
    def is_development(self) -> bool:
        return self.environment == Environment.DEVELOPMENT
    
    @property
    def base_dir(self) -> Path:
        return Path(__file__).parent.parent.parent
    
    @property
    def logs_dir(self) -> Path:
        return self.base_dir / "logs"
    
    @property
    def models_dir(self) -> Path:
        return self.base_dir / "models"
    
    @property
    def datasets_dir(self) -> Path:
        return self.base_dir / "datasets"
    
    def create_directories(self):
        """Create necessary directories if they don't exist"""
        directories = [self.logs_dir, self.models_dir, self.datasets_dir]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_cuda_devices(self) -> List[int]:
        """Parse CUDA device IDs"""
        return [int(device.strip()) for device in self.cuda_visible_devices.split(',')]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary"""
        return self.dict()
    
    def save_config(self, file_path: Optional[str] = None):
        """Save current configuration to file"""
        if file_path is None:
            file_path = self.base_dir / "config" / "current_settings.json"
        
        with open(file_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    @classmethod
    def load_from_file(cls, file_path: str) -> 'Settings':
        """Load configuration from file"""
        with open(file_path, 'r') as f:
            config_data = json.load(f)
        return cls(**config_data)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        env_prefix = "MEDICAL_CHATBOT_"

# Global settings instance
settings = Settings()

# Initialize directories on import
settings.create_directories()

def get_settings() -> Settings:
    """Get the global settings instance"""
    return settings

def update_settings(**kwargs) -> Settings:
    """Update settings with new values"""
    global settings
    for key, value in kwargs.items():
        if hasattr(settings, key):
            setattr(settings, key, value)
    return settings

def reset_settings() -> Settings:
    """Reset settings to default values"""
    global settings
    settings = Settings()
    return settings

# Environment-specific configurations
ENVIRONMENT_CONFIGS = {
    Environment.DEVELOPMENT: {
        "debug_mode": True,
        "log_level": LogLevel.DEBUG,
        "reload": True,
        "enable_fine_tuning": True,
        "auto_model_update": False,
    },
    Environment.STAGING: {
        "debug_mode": True,
        "log_level": LogLevel.INFO,
        "reload": False,
        "enable_fine_tuning": False,
        "auto_model_update": True,
    },
    Environment.PRODUCTION: {
        "debug_mode": False,
        "log_level": LogLevel.WARNING,
        "reload": False,
        "enable_fine_tuning": False,
        "auto_model_update": False,
        "workers": 4,
    }
}

def apply_environment_config(environment: Environment = None):
    """Apply environment-specific configuration"""
    if environment is None:
        environment = settings.environment
    
    env_config = ENVIRONMENT_CONFIGS.get(environment, {})
    update_settings(**env_config)

# Apply environment config on module import
apply_environment_config()

# Logging configuration
def setup_logging():
    """Setup logging configuration"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Create logs directory
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, settings.log_level.value),
        format=log_format,
        handlers=[
            logging.FileHandler(settings.logs_dir / "application.log"),
            logging.StreamHandler()
        ]
    )
    
    # Set specific loggers
    loggers = ['uvicorn', 'fastapi', 'pinecone', 'transformers', 'torch']
    for logger_name in loggers:
        logger = logging.getLogger(logger_name)
        logger.setLevel(getattr(logging, settings.log_level.value))

# Setup logging on module import
setup_logging()

if __name__ == "__main__":
    # Print current configuration
    print("Current Configuration:")
    print(json.dumps(settings.to_dict(), indent=2, default=str))
"""
Custom exception classes for Medical Chatbot
Provides specific exceptions for different system components
"""

class ChatbotError(Exception):
    """Base exception for chatbot-related errors"""
    
    def __init__(self, message: str, error_code: str = None, details: dict = None):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
    
    def to_dict(self) -> dict:
        """Convert exception to dictionary"""
        return {
            'error_type': self.__class__.__name__,
            'message': self.message,
            'error_code': self.error_code,
            'details': self.details
        }

class ModelError(ChatbotError):
    """Exception for AI model-related errors"""
    
    def __init__(self, message: str, model_name: str = None, **kwargs):
        super().__init__(message, **kwargs)
        self.model_name = model_name

class RateLimitError(ChatbotError):
    """Exception for rate limiting errors"""
    
    def __init__(self, message: str, retry_after: int = None, **kwargs):
        super().__init__(message, **kwargs)
        self.retry_after = retry_after

class FileProcessingError(ChatbotError):
    """Exception for file processing errors"""
    
    def __init__(self, message: str, file_name: str = None, **kwargs):
        super().__init__(message, **kwargs)
        self.file_name = file_name

class RetrievalError(ChatbotError):
    """Exception for vector database retrieval errors"""
    
    def __init__(self, message: str, query: str = None, **kwargs):
        super().__init__(message, **kwargs)
        self.query = query

class ChainError(ChatbotError):
    """Exception for model chain processing errors"""
    
    def __init__(self, message: str, chain_strategy: str = None, **kwargs):
        super().__init__(message, **kwargs)
        self.chain_strategy = chain_strategy

class MemoryError(ChatbotError):
    """Exception for memory management errors"""
    
    def __init__(self, message: str, session_id: str = None, **kwargs):
        super().__init__(message, **kwargs)
        self.session_id = session_id

class ConfigurationError(ChatbotError):
    """Exception for configuration-related errors"""
    
    def __init__(self, message: str, config_section: str = None, **kwargs):
        super().__init__(message, **kwargs)
        self.config_section = config_section

class AuthenticationError(ChatbotError):
    """Exception for authentication-related errors"""
    
    def __init__(self, message: str, user_id: str = None, **kwargs):
        super().__init__(message, **kwargs)
        self.user_id = user_id

class ValidationError(ChatbotError):
    """Exception for input validation errors"""
    
    def __init__(self, message: str, field_name: str = None, **kwargs):
        super().__init__(message, **kwargs)
        self.field_name = field_name
"""
Middleware module for Medical Chatbot API
Provides CORS, authentication, rate limiting, and security middleware
"""

from .cors import setup_cors, get_cors_config
from .auth import (
    setup_auth_middleware, 
    get_current_user, 
    get_optional_user,
    get_authenticated_user,
    require_permissions,
    jwt_manager,
    api_key_manager,
    create_dev_token,
    get_auth_config
)
from .rate_limiting import (
    setup_rate_limiting,
    get_rate_limit_info,
    configure_rate_limits,
    get_rate_limit_config,
    bypass_rate_limit,
    rate_limiter
)

__all__ = [
    # CORS
    'setup_cors',
    'get_cors_config',
    
    # Authentication
    'setup_auth_middleware',
    'get_current_user',
    'get_optional_user', 
    'get_authenticated_user',
    'require_permissions',
    'jwt_manager',
    'api_key_manager',
    'create_dev_token',
    'get_auth_config',
    
    # Rate Limiting
    'setup_rate_limiting',
    'get_rate_limit_info',
    'configure_rate_limits',
    'get_rate_limit_config',
    'bypass_rate_limit',
    'rate_limiter'
]
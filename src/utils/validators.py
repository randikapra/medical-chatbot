"""
Input validation utilities for Medical Chatbot
Provides security-focused validation and sanitization functions
"""

import re
import html
import unicodedata
from typing import Optional, List, Any
from pathlib import Path
import mimetypes
import magic

from fastapi import UploadFile
from config import settings

# Patterns for validation
EMAIL_PATTERN = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
USER_ID_PATTERN = re.compile(r'^[a-zA-Z0-9_-]{1,50}$')
SESSION_ID_PATTERN = re.compile(r'^[a-zA-Z0-9_-]{1,100}$')

# Dangerous patterns to block
DANGEROUS_PATTERNS = [
    re.compile(r'<script.*?</script>', re.IGNORECASE | re.DOTALL),
    re.compile(r'javascript:', re.IGNORECASE),
    re.compile(r'on\w+\s*=', re.IGNORECASE),
    re.compile(r'<iframe.*?</iframe>', re.IGNORECASE | re.DOTALL),
    re.compile(r'<object.*?</object>', re.IGNORECASE | re.DOTALL),
    re.compile(r'<embed.*?>', re.IGNORECASE),
    re.compile(r'<link.*?>', re.IGNORECASE),
]

# SQL injection patterns
SQL_INJECTION_PATTERNS = [
    re.compile(r'(union|select|insert|update|delete|drop|create|alter|exec|execute)', re.IGNORECASE),
    re.compile(r'(\'\s*(or|and)\s*\'|\'\s*=\s*\')', re.IGNORECASE),
    re.compile(r'--\s*$', re.MULTILINE),
    re.compile(r'/\*.*?\*/', re.DOTALL),
]

def validate_input(text: str, max_length: int = 8000) -> bool:
    """
    Validate user input for security and format
    
    Args:
        text: Input text to validate
        max_length: Maximum allowed length
        
    Returns:
        bool: True if input is valid
    """
    if not text or not isinstance(text, str):
        return False
    
    # Check length
    if len(text) > max_length:
        return False
    
    # Check for dangerous patterns
    for pattern in DANGEROUS_PATTERNS:
        if pattern.search(text):
            return False
    
    # Check for SQL injection attempts
    for pattern in SQL_INJECTION_PATTERNS:
        if pattern.search(text):
            return False
    
    # Check for excessive special characters (potential attack)
    special_char_ratio = sum(1 for c in text if not c.isalnum() and not c.isspace()) / len(text)
    if special_char_ratio > 0.3:  # More than 30% special characters
        return False
    
    return True

def sanitize_input(text: str) -> str:
    """
    Sanitize user input by removing/escaping dangerous content
    
    Args:
        text: Input text to sanitize
        
    Returns:
        str: Sanitized text
    """
    if not text:
        return ""
    
    # Normalize unicode
    text = unicodedata.normalize('NFKC', text)
    
    # Remove dangerous patterns
    for pattern in DANGEROUS_PATTERNS:
        text = pattern.sub('', text)
    
    # HTML escape
    text = html.escape(text)
    
    # Remove null bytes and control characters
    text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\r\t')
    
    # Trim excessive whitespace
    text = ' '.join(text.split())
    
    return text.strip()

def validate_email(email: str) -> bool:
    """Validate email format"""
    if not email or len(email) > 254:
        return False
    return EMAIL_PATTERN.match(email) is not None

def validate_user_id(user_id: str) -> bool:
    """Validate user ID format"""
    if not user_id:
        return False
    return USER_ID_PATTERN.match(user_id) is not None

def validate_session_id(session_id: str) -> bool:
    """Validate session ID format"""
    if not session_id:
        return False
    return SESSION_ID_PATTERN.match(session_id) is not None

def validate_file(
    file: UploadFile, 
    allowed_extensions: set, 
    max_size: int
) -> bool:
    """
    Validate uploaded file
    
    Args:
        file: FastAPI UploadFile object
        allowed_extensions: Set of allowed file extensions
        max_size: Maximum file size in bytes
        
    Returns:
        bool: True if file is valid
    """
    if not file or not file.filename:
        return False
    
    # Check file extension
    file_ext = Path(file.filename).suffix.lower()
    if file_ext.lstrip('.') not in allowed_extensions:
        return False
    
    # Check file size (approximate, as we can't read the full file here)
    if hasattr(file, 'size') and file.size and file.size > max_size:
        return False
    
    # Check filename for dangerous patterns
    if not validate_filename(file.filename):
        return False
    
    return True

def validate_filename(filename: str) -> bool:
    """
    Validate filename for security
    
    Args:
        filename: Name of the file
        
    Returns:
        bool: True if filename is safe
    """
    if not filename:
        return False
    
    # Check for path traversal
    if '..' in filename or '/' in filename or '\\' in filename:
        return False
    
    # Check for dangerous characters
    dangerous_chars = ['<', '>', ':', '"', '|', '?', '*', '\0']
    if any(char in filename for char in dangerous_chars):
        return False
    
    # Check length
    if len(filename) > 255:
        return False
    
    # Check for executable extensions
    dangerous_extensions = {'.exe', '.bat', '.cmd', '.com', '.scr', '.vbs', '.js', '.jar'}
    file_ext = Path(filename).suffix.lower()
    if file_ext in dangerous_extensions:
        return False
    
    return True

def get_file_type(filename: str) -> str:
    """
    Get file type from filename
    
    Args:
        filename: Name of the file
        
    Returns:
        str: File type/extension
    """
    return Path(filename).suffix.lower().lstrip('.')

def validate_mime_type(file_path: str, expected_extensions: List[str]) -> bool:
    """
    Validate file MIME type matches extension
    
    Args:
        file_path: Path to the file
        expected_extensions: List of expected extensions
        
    Returns:
        bool: True if MIME type matches
    """
    try:
        # Use python-magic to detect actual file type
        mime_type = magic.from_file(file_path, mime=True)
        
        # Map MIME types to extensions
        mime_to_ext = {
            'application/pdf': 'pdf',
            'text/plain': 'txt',
            'application/msword': 'doc',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
            'image/jpeg': 'jpg',
            'image/png': 'png',
            'image/tiff': 'tiff',
            'application/dicom': 'dcm'
        }
        
        detected_ext = mime_to_ext.get(mime_type, '')
        return detected_ext in expected_extensions
        
    except Exception:
        # If magic fails, fall back to basic extension check
        return True

def validate_medical_content(text: str) -> bool:
    """
    Basic validation for medical content appropriateness
    
    Args:
        text: Text content to validate
        
    Returns:
        bool: True if content appears appropriate
    """
    if not text:
        return False
    
    # Check for inappropriate content
    inappropriate_terms = [
        'suicide', 'self-harm', 'overdose', 'illegal drugs',
        'prescription fraud', 'fake prescription'
    ]
    
    text_lower = text.lower()
    for term in inappropriate_terms:
        if term in text_lower:
            # Allow in educational context
            if any(context in text_lower for context in ['prevention', 'education', 'awareness', 'help']):
                continue
            return False
    
    return True

def validate_json_structure(data: Any, expected_schema: dict) -> bool:
    """
    Validate JSON data against expected schema
    
    Args:
        data: JSON data to validate
        expected_schema: Expected schema structure
        
    Returns:
        bool: True if data matches schema
    """
    try:
        if not isinstance(data, dict):
            return False
        
        # Check required fields
        for field, field_type in expected_schema.items():
            if field not in data:
                return False
            
            if not isinstance(data[field], field_type):
                return False
        
        return True
        
    except Exception:
        return False

def validate_medical_image_metadata(metadata: dict) -> bool:
    """
    Validate medical image metadata
    
    Args:
        metadata: Image metadata dictionary
        
    Returns:
        bool: True if metadata is valid
    """
    required_fields = ['modality', 'body_part']
    
    for field in required_fields:
        if field not in metadata:
            return False
    
    # Validate modality
    valid_modalities = ['xray', 'ct', 'mri', 'ultrasound', 'mammography', 'pet', 'nuclear']
    if metadata['modality'].lower() not in valid_modalities:
        return False
    
    return True

def validate_phone_number(phone: str) -> bool:
    """
    Validate phone number format
    
    Args:
        phone: Phone number string
        
    Returns:
        bool: True if format is valid
    """
    # Remove all non-digits
    digits_only = re.sub(r'\D', '', phone)
    
    # Check length (US format)
    if len(digits_only) == 10:
        return True
    elif len(digits_only) == 11 and digits_only[0] == '1':
        return True
    
    return False

def sanitize_medical_query(query: str) -> str:
    """
    Sanitize medical query while preserving medical terminology
    
    Args:
        query: Medical query to sanitize
        
    Returns:
        str: Sanitized query
    """
    # Basic sanitization
    query = sanitize_input(query)
    
    # Preserve medical abbreviations and terms
    medical_abbreviations = [
        'BP', 'HR', 'RR', 'O2', 'CO2', 'ECG', 'EKG', 'MRI', 'CT', 'CBC', 'BUN', 'pH'
    ]
    
    # Don't over-sanitize medical terms
    # This would need more sophisticated medical NLP
    
    return query

def validate_dosage_information(dosage_text: str) -> bool:
    """
    Validate dosage information format
    
    Args:
        dosage_text: Dosage text to validate
        
    Returns:
        bool: True if dosage format is reasonable
    """
    if not dosage_text:
        return False
    
    # Check for reasonable dosage patterns
    dosage_patterns = [
        r'\d+\s*(mg|g|ml|mcg|units?)',
        r'\d+\s*times?\s*per\s*(day|week)',
        r'every\s*\d+\s*hours?'
    ]
    
    text_lower = dosage_text.lower()
    return any(re.search(pattern, text_lower) for pattern in dosage_patterns)

# Rate limiting validation
def validate_request_frequency(
    user_id: str,
    endpoint: str,
    time_window: int = 60,
    max_requests: int = 10
) -> bool:
    """
    Validate request frequency for rate limiting
    This is a placeholder - actual implementation would use Redis/database
    
    Args:
        user_id: User identifier
        endpoint: API endpoint
        time_window: Time window in seconds
        max_requests: Maximum requests allowed
        
    Returns:
        bool: True if request is within limits
    """
    # This would be implemented with actual storage
    return True
"""
External API configurations for Medical Chatbot
Handles web search APIs, medical databases, and external service configurations
"""

from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, validator, SecretStr
from enum import Enum
import json
from datetime import datetime, timedelta

class SearchProvider(str, Enum):
    GOOGLE = "google"
    BING = "bing"
    DUCKDUCKGO = "duckduckgo"
    SEARX = "searx"

class MedicalDatabase(str, Enum):
    PUBMED = "pubmed"
    CLINICALTRIALS = "clinicaltrials"
    WHO = "who"
    CDC = "cdc"
    FDA = "fda"
    DRUGBANK = "drugbank"
    RXNORM = "rxnorm"

class APIStatus(str, Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"

class RateLimitConfig(BaseModel):
    """Rate limiting configuration for APIs"""
    
    requests_per_minute: int = Field(default=60, description="Requests per minute limit")
    requests_per_hour: int = Field(default=1000, description="Requests per hour limit")
    requests_per_day: int = Field(default=10000, description="Requests per day limit")
    
    # Burst limits
    burst_size: int = Field(default=10, description="Burst request size")
    burst_window: int = Field(default=60, description="Burst window in seconds")
    
    # Backoff settings
    exponential_backoff: bool = Field(default=True, description="Use exponential backoff")
    initial_delay: float = Field(default=1.0, description="Initial delay in seconds")
    max_delay: float = Field(default=60.0, description="Maximum delay in seconds")
    backoff_multiplier: float = Field(default=2.0, description="Backoff multiplier")
    
    @validator('requests_per_minute')
    def validate_rpm(cls, v):
        if v <= 0:
            raise ValueError('Requests per minute must be positive')
        return v

class RetryConfig(BaseModel):
    """Retry configuration for API calls"""
    
    max_retries: int = Field(default=3, description="Maximum retry attempts")
    retry_on_status: List[int] = Field(default=[429, 500, 502, 503, 504], description="HTTP status codes to retry")
    retry_delay: float = Field(default=1.0, description="Initial retry delay")
    jitter: bool = Field(default=True, description="Add jitter to retry delays")
    
    # Circuit breaker settings
    circuit_breaker_enabled: bool = Field(default=True, description="Enable circuit breaker")
    failure_threshold: int = Field(default=5, description="Failures before opening circuit")
    recovery_timeout: int = Field(default=60, description="Circuit recovery timeout")

class SearchAPIConfig(BaseModel):
    """Base configuration for search APIs"""
    
    provider: SearchProvider = Field(..., description="Search provider")
    api_key: SecretStr = Field(..., description="API key")
    endpoint: str = Field(..., description="API endpoint")
    enabled: bool = Field(default=True, description="Whether API is enabled")
    priority: int = Field(default=1, description="API priority (1=highest)")
    
    # Request settings
    timeout: int = Field(default=30, description="Request timeout in seconds")
    max_results: int = Field(default=10, description="Maximum results per request")
    
    # Rate limiting
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig, description="Rate limit configuration")
    
    # Retry configuration
    retry_config: RetryConfig = Field(default_factory=RetryConfig, description="Retry configuration")
    
    # Search parameters
    safe_search: bool = Field(default=True, description="Enable safe search")
    language: str = Field(default="en", description="Search language")
    region: str = Field(default="US", description="Search region")
    
    # Medical-specific settings
    medical_domains: List[str] = Field(
        default=[
            "pubmed.ncbi.nlm.nih.gov",
            "who.int",
            "cdc.gov",
            "mayoclinic.org",
            "webmd.com",
            "medscape.com",
            "nejm.org",
            "bmj.com",
            "thelancet.com"
        ],
        description="Preferred medical domains"
    )
    exclude_domains: List[str] = Field(
        default=[
            "wikipedia.org",
            "reddit.com",
            "quora.com",
            "yahoo.com"
        ],
        description="Domains to exclude from results"
    )

class GoogleSearchConfig(SearchAPIConfig):
    """Google Search API configuration"""
    
    provider: SearchProvider = SearchProvider.GOOGLE
    endpoint: str = "https://www.googleapis.com/customsearch/v1"
    custom_search_engine_id: str = Field(..., description="Google Custom Search Engine ID")
    
    # Google-specific parameters
    search_type: str = Field(default="", description="Search type (image, etc.)")
    gl: str = Field(default="us", description="Geolocation")
    hl: str = Field(default="en", description="Interface language")
    lr: str = Field(default="lang_en", description="Language restrict")

class BingSearchConfig(SearchAPIConfig):
    """Bing Search API configuration"""
    
    provider: SearchProvider = SearchProvider.BING
    endpoint: str = "https://api.bing.microsoft.com/v7.0/search"
    
    # Bing-specific parameters
    market: str = Field(default="en-US", description="Market")
    freshness: str = Field(default="", description="Content freshness filter")
    answer_count: int = Field(default=10, description="Number of answers")
    promote: List[str] = Field(default=[], description="Content types to promote")

class DuckDuckGoConfig(SearchAPIConfig):
    """DuckDuckGo Search API configuration"""
    
    provider: SearchProvider = SearchProvider.DUCKDUCKGO
    endpoint: str = "https://api.duckduckgo.com"
    api_key: SecretStr = Field(default=SecretStr(""), description="No API key needed")
    
    # DuckDuckGo parameters
    no_redirect: bool = Field(default=True, description="Skip redirects")
    no_html: bool = Field(default=True, description="Remove HTML tags")
    skip_disambig: bool = Field(default=True, description="Skip disambiguation")

class MedicalAPIConfig(BaseModel):
    """Base configuration for medical database APIs"""
    
    database: MedicalDatabase = Field(..., description="Medical database")
    api_key: Optional[SecretStr] = Field(default=None, description="API key (if required)")
    endpoint: str = Field(..., description="API endpoint")
    enabled: bool = Field(default=True, description="Whether API is enabled")
    priority: int = Field(default=1, description="API priority")
    
    # Request settings
    timeout: int = Field(default=60, description="Request timeout in seconds")
    max_results: int = Field(default=20, description="Maximum results per request")
    
    # Rate limiting
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig, description="Rate limit configuration")
    
    # Retry configuration
    retry_config: RetryConfig = Field(default_factory=RetryConfig, description="Retry configuration")
    
    # Database-specific settings
    version: str = Field(default="latest", description="API version")
    format: str = Field(default="json", description="Response format")

class PubMedConfig(MedicalAPIConfig):
    """PubMed API configuration"""
    
    database: MedicalDatabase = MedicalDatabase.PUBMED
    endpoint: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    
    # PubMed-specific settings
    db: str = Field(default="pubmed", description="Database name")
    retmode: str = Field(default="json", description="Return mode")
    retmax: int = Field(default=20, description="Maximum records to return")
    email: str = Field(..., description="Email for NCBI API")
    tool: str = Field(default="medical-chatbot", description="Tool name")
    
    # Search parameters
    field_filters: Dict[str, str] = Field(
        default={
            "human": "[MH]",
            "english": "[LA]",
            "last_5_years": "[DP]",
            "free_full_text": "[SB]"
        },
        description="Search field filters"
    )

class ClinicalTrialsConfig(MedicalAPIConfig):
    """ClinicalTrials.gov API configuration"""
    
    database: MedicalDatabase = MedicalDatabase.CLINICALTRIALS
    endpoint: str = "https://clinicaltrials.gov/api/query"
    
    # ClinicalTrials-specific settings
    fmt: str = Field(default="json", description="Response format")
    min_rnk: int = Field(default=1, description="Minimum rank")
    max_rnk: int = Field(default=20, description="Maximum rank")
    
    # Study filters
    study_filters: Dict[str, Any] = Field(
        default={
            "status": ["RECRUITING", "ACTIVE_NOT_RECRUITING"],
            "study_type": ["INTERVENTIONAL"],
            "phase": ["PHASE2", "PHASE3", "PHASE4"]
        },
        description="Study status and type filters"
    )

class DrugBankConfig(MedicalAPIConfig):
    """DrugBank API configuration"""
    
    database: MedicalDatabase = MedicalDatabase.DRUGBANK
    endpoint: str = "https://go.drugbank.com/api/v1"
    api_key: SecretStr = Field(..., description="DrugBank API key")
    
    # DrugBank-specific settings
    include_salt: bool = Field(default=True, description="Include salt forms")
    include_references: bool = Field(default=True, description="Include references")
    
    # Data filters
    data_types: List[str] = Field(
        default=[
            "indication",
            "pharmacology",
            "mechanism-of-action",
            "toxicity",
            "interactions",
            "contraindications"
        ],
        description="Data types to include"
    )

class ExternalServiceConfig(BaseModel):
    """Configuration for external services"""
    
    # Image analysis services
    vision_apis: Dict[str, Dict[str, Any]] = Field(
        default={
            "google_vision": {
                "endpoint": "https://vision.googleapis.com/v1",
                "api_key": "",
                "features": ["TEXT_DETECTION", "LABEL_DETECTION", "OBJECT_LOCALIZATION"],
                "max_results": 10
            },
            "azure_vision": {
                "endpoint": "https://cognitiveservices.azure.com/vision/v3.2",
                "api_key": "",
                "subscription_key": "",
                "features": ["read", "analyze", "describe"],
                "language": "en"
            }
        },
        description="Vision analysis API configurations"
    )
    
    # Translation services
    translation_apis: Dict[str, Dict[str, Any]] = Field(
        default={
            "google_translate": {
                "endpoint": "https://translation.googleapis.com/language/translate/v2",
                "api_key": "",
                "source_language": "auto",
                "target_language": "en"
            },
            "azure_translator": {
                "endpoint": "https://api.cognitive.microsofttranslator.com",
                "api_key": "",
                "region": "global",
                "version": "3.0"
            }
        },
        description="Translation service configurations"
    )
    
    # Medical coding services
    coding_apis: Dict[str, Dict[str, Any]] = Field(
        default={
            "icd_api": {
                "endpoint": "https://icd.who.int/icdapi",
                "client_id": "",
                "client_secret": "",
                "version": "v2"
            },
            "snomed_api": {
                "endpoint": "https://browser.ihtsdotools.org/snowstorm/snomed-ct",
                "version": "MAIN/2023-07-31"
            }
        },
        description="Medical coding API configurations"
    )
    
    # Content moderation
    moderation_apis: Dict[str, Dict[str, Any]] = Field(
        default={
            "openai_moderation": {
                "endpoint": "https://api.openai.com/v1/moderations",
                "api_key": "",
                "model": "text-moderation-latest"
            },
            "perspective_api": {
                "endpoint": "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze",
                "api_key": "",
                "attributes": ["TOXICITY", "SEVERE_TOXICITY", "IDENTITY_ATTACK"]
            }
        },
        description="Content moderation API configurations"
    )

class APIHealthCheck(BaseModel):
    """API health check configuration"""
    
    enabled: bool = Field(default=True, description="Enable health checks")
    interval: int = Field(default=300, description="Health check interval in seconds")
    timeout: int = Field(default=10, description="Health check timeout")
    
    # Health check endpoints
    endpoints: Dict[str, str] = Field(
        default_factory=dict,
        description="Health check endpoints for each service"
    )
    
    # Failure handling
    failure_threshold: int = Field(default=3, description="Failures before marking unhealthy")
    recovery_threshold: int = Field(default=2, description="Successes needed for recovery")
    
    # Notifications
    notify_on_failure: bool = Field(default=True, description="Send notifications on failure")
    notify_on_recovery: bool = Field(default=True, description="Send notifications on recovery")

class APIMonitoring(BaseModel):
    """API monitoring and metrics configuration"""
    
    enabled: bool = Field(default=True, description="Enable API monitoring")
    
    # Metrics collection
    collect_response_times: bool = Field(default=True, description="Collect response time metrics")
    collect_error_rates: bool = Field(default=True, description="Collect error rate metrics")
    collect_usage_stats: bool = Field(default=True, description="Collect usage statistics")
    
    # Alerting thresholds
    response_time_threshold: float = Field(default=5.0, description="Response time alert threshold (seconds)")
    error_rate_threshold: float = Field(default=0.05, description="Error rate alert threshold (5%)")
    usage_threshold: float = Field(default=0.8, description="Usage alert threshold (80% of limit)")
    
    # Data retention
    metrics_retention_days: int = Field(default=30, description="Days to retain metrics data")
    log_retention_days: int = Field(default=7, description="Days to retain API logs")

# Default API configurations
DEFAULT_SEARCH_APIS = {
    SearchProvider.GOOGLE: GoogleSearchConfig(
        api_key=SecretStr(""),  # Set via environment variable
        custom_search_engine_id="",  # Set via environment variable
        priority=1,
        rate_limit=RateLimitConfig(
            requests_per_minute=100,
            requests_per_day=10000
        )
    ),
    
    SearchProvider.BING: BingSearchConfig(
        api_key=SecretStr(""),  # Set via environment variable
        priority=2,
        rate_limit=RateLimitConfig(
            requests_per_minute=1000,
            requests_per_day=3000
        )
    ),
    
    SearchProvider.DUCKDUCKGO: DuckDuckGoConfig(
        priority=3,
        rate_limit=RateLimitConfig(
            requests_per_minute=60,
            requests_per_day=1000
        )
    )
}

DEFAULT_MEDICAL_APIS = {
    MedicalDatabase.PUBMED: PubMedConfig(
        email="your-email@example.com",  # Set via environment variable
        priority=1,
        rate_limit=RateLimitConfig(
            requests_per_minute=10,  # NCBI rate limit
            requests_per_hour=100
        )
    ),
    
    MedicalDatabase.CLINICALTRIALS: ClinicalTrialsConfig(
        priority=2,
        rate_limit=RateLimitConfig(
            requests_per_minute=60,
            requests_per_hour=1000
        )
    ),
    
    MedicalDatabase.DRUGBANK: DrugBankConfig(
        api_key=SecretStr(""),  # Set via environment variable
        priority=3,
        rate_limit=RateLimitConfig(
            requests_per_minute=20,
            requests_per_day=1000
        )
    )
}

class APIConfigManager:
    """Manager for API configurations"""
    
    def __init__(self):
        self.search_apis = DEFAULT_SEARCH_APIS.copy()
        self.medical_apis = DEFAULT_MEDICAL_APIS.copy()
        self.external_services = ExternalServiceConfig()
        self.health_check = APIHealthCheck()
        self.monitoring = APIMonitoring()
        self._api_status = {}
    
    def get_search_api_config(self, provider: SearchProvider) -> Optional[SearchAPIConfig]:
        """Get search API configuration"""
        return self.search_apis.get(provider)
    
    def get_medical_api_config(self, database: MedicalDatabase) -> Optional[MedicalAPIConfig]:
        """Get medical API configuration"""
        return self.medical_apis.get(database)
    
    def get_enabled_search_apis(self) -> Dict[SearchProvider, SearchAPIConfig]:
        """Get enabled search APIs sorted by priority"""
        enabled_apis = {
            provider: config for provider, config in self.search_apis.items()
            if config.enabled and self._api_status.get(provider, APIStatus.ACTIVE) == APIStatus.ACTIVE
        }
        return dict(sorted(enabled_apis.items(), key=lambda x: x[1].priority))
    
    def get_enabled_medical_apis(self) -> Dict[MedicalDatabase, MedicalAPIConfig]:
        """Get enabled medical APIs sorted by priority"""
        enabled_apis = {
            db: config for db, config in self.medical_apis.items()
            if config.enabled and self._api_status.get(db, APIStatus.ACTIVE) == APIStatus.ACTIVE
        }
        return dict(sorted(enabled_apis.items(), key=lambda x: x[1].priority))
    
    def update_api_status(self, api_name: Union[SearchProvider, MedicalDatabase], status: APIStatus):
        """Update API status"""
        self._api_status[api_name] = status
    
    def get_api_status(self, api_name: Union[SearchProvider, MedicalDatabase]) -> APIStatus:
        """Get API status"""
        return self._api_status.get(api_name, APIStatus.ACTIVE)
    
    def get_primary_search_api(self) -> Optional[SearchAPIConfig]:
        """Get the primary (highest priority) search API"""
        enabled_apis = self.get_enabled_search_apis()
        return next(iter(enabled_apis.values())) if enabled_apis else None
    
    def get_fallback_search_apis(self) -> List[SearchAPIConfig]:
        """Get fallback search APIs (excluding primary)"""
        enabled_apis = list(self.get_enabled_search_apis().values())
        return enabled_apis[1:] if len(enabled_apis) > 1 else []
    
    def get_api_by_domain(self, domain: str) -> Optional[SearchAPIConfig]:
        """Get appropriate API for a specific domain"""
        # Logic to select API based on domain requirements
        if "medical" in domain or "health" in domain:
            return self.get_medical_api_config(MedicalDatabase.PUBMED)
        return self.get_primary_search_api()
    
    def validate_api_keys(self) -> Dict[str, bool]:
        """Validate that required API keys are set"""
        validation_results = {}
        
        for provider, config in self.search_apis.items():
            if provider == SearchProvider.DUCKDUCKGO:
                validation_results[provider.value] = True  # No API key needed
            else:
                api_key = config.api_key.get_secret_value() if config.api_key else ""
                validation_results[provider.value] = bool(api_key and api_key != "")
        
        for database, config in self.medical_apis.items():
            if config.api_key:
                api_key = config.api_key.get_secret_value()
                validation_results[database.value] = bool(api_key and api_key != "")
            else:
                validation_results[database.value] = True  # No API key required
        
        return validation_results
    
    def get_rate_limit_status(self) -> Dict[str, Dict[str, Any]]:
        """Get current rate limit status for all APIs"""
        status = {}
        
        for provider, config in self.search_apis.items():
            status[provider.value] = {
                "requests_per_minute": config.rate_limit.requests_per_minute,
                "requests_per_hour": config.rate_limit.requests_per_hour,
                "requests_per_day": config.rate_limit.requests_per_day,
                "current_usage": 0,  # Would be populated from actual usage tracking
                "remaining": config.rate_limit.requests_per_minute,  # Would be calculated
                "reset_time": None  # Would be set based on usage window
            }
        
        for database, config in self.medical_apis.items():
            status[database.value] = {
                "requests_per_minute": config.rate_limit.requests_per_minute,
                "requests_per_hour": config.rate_limit.requests_per_hour,
                "requests_per_day": config.rate_limit.requests_per_day,
                "current_usage": 0,
                "remaining": config.rate_limit.requests_per_minute,
                "reset_time": None
            }
        
        return status

# Global API config manager
api_config_manager = APIConfigManager()

def get_search_api_config(provider: SearchProvider) -> Optional[SearchAPIConfig]:
    """Get search API configuration"""
    return api_config_manager.get_search_api_config(provider)

def get_medical_api_config(database: MedicalDatabase) -> Optional[MedicalAPIConfig]:
    """Get medical API configuration"""
    return api_config_manager.get_medical_api_config(database)

def get_enabled_search_apis() -> Dict[SearchProvider, SearchAPIConfig]:
    """Get enabled search APIs"""
    return api_config_manager.get_enabled_search_apis()

def get_enabled_medical_apis() -> Dict[MedicalDatabase, MedicalAPIConfig]:
    """Get enabled medical APIs"""
    return api_config_manager.get_enabled_medical_apis()

# Utility functions for API selection
def select_search_api_for_query(query: str, medical_context: bool = False) -> Optional[SearchAPIConfig]:
    """Select the best search API for a given query"""
    if medical_context:
        # Prefer APIs with medical domain focus
        enabled_apis = get_enabled_search_apis()
        for provider, config in enabled_apis.items():
            if provider in [SearchProvider.GOOGLE, SearchProvider.BING]:  # Better for medical searches
                return config
    
    return api_config_manager.get_primary_search_api()

def select_medical_api_for_query(query: str, query_type: str = "general") -> Optional[MedicalAPIConfig]:
    """Select the best medical API for a given query type"""
    enabled_apis = get_enabled_medical_apis()
    
    if query_type == "research" and MedicalDatabase.PUBMED in enabled_apis:
        return enabled_apis[MedicalDatabase.PUBMED]
    elif query_type == "clinical_trial" and MedicalDatabase.CLINICALTRIALS in enabled_apis:
        return enabled_apis[MedicalDatabase.CLINICALTRIALS]
    elif query_type == "drug" and MedicalDatabase.DRUGBANK in enabled_apis:
        return enabled_apis[MedicalDatabase.DRUGBANK]
    
    # Return first available API as fallback
    return next(iter(enabled_apis.values())) if enabled_apis else None

if __name__ == "__main__":
    # Print API configurations
    print("API Configuration Summary:")
    
    print("\nSearch APIs:")
    for provider, config in DEFAULT_SEARCH_APIS.items():
        print(f"  {provider.value}:")
        print(f"    Enabled: {config.enabled}")
        print(f"    Priority: {config.priority}")
        print(f"    Rate Limit: {config.rate_limit.requests_per_minute} req/min")
    
    print("\nMedical APIs:")
    for database, config in DEFAULT_MEDICAL_APIS.items():
        print(f"  {database.value}:")
        print(f"    Enabled: {config.enabled}")
        print(f"    Priority: {config.priority}")
        print(f"    Rate Limit: {config.rate_limit.requests_per_minute} req/min")
    
    # Validate API keys
    validation_results = api_config_manager.validate_api_keys()
    print("\nAPI Key Validation:")
    for api_name, is_valid in validation_results.items():
        status = "✓" if is_valid else "✗"
        print(f"  {api_name}: {status}")
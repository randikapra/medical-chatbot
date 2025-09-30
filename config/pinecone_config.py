"""
Pinecone Vector Database configuration for Medical Chatbot
Handles index management, metadata schemas, and search configurations
"""

from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, validator
from enum import Enum
import json
from datetime import datetime

class IndexType(str, Enum):
    MEDICAL_DOCUMENTS = "medical_documents"
    RESEARCH_PAPERS = "research_papers"
    DRUG_INFORMATION = "drug_information"
    CLINICAL_NOTES = "clinical_notes"
    IMAGE_EMBEDDINGS = "image_embeddings"
    CONVERSATION_HISTORY = "conversation_history"

class MetricType(str, Enum):
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOTPRODUCT = "dotproduct"

class PodType(str, Enum):
    S1_X1 = "s1.x1"
    S1_X2 = "s1.x2"
    S1_X4 = "s1.x4"
    P1_X1 = "p1.x1"
    P1_X2 = "p1.x2"
    P2_X1 = "p2.x1"

class IndexConfig(BaseModel):
    """Configuration for a Pinecone index"""
    
    name: str = Field(..., description="Index name")
    dimension: int = Field(..., description="Vector dimension")
    metric: MetricType = Field(default=MetricType.COSINE, description="Distance metric")
    pod_type: PodType = Field(default=PodType.S1_X1, description="Pod type for index")
    replicas: int = Field(default=1, description="Number of replicas")
    shards: int = Field(default=1, description="Number of shards")
    
    # Metadata Configuration
    metadata_config: Dict[str, str] = Field(
        default_factory=dict,
        description="Metadata field configurations"
    )
    
    # Index Settings
    enable_hybrid_search: bool = Field(default=False, description="Enable hybrid search")
    sparse_values_enabled: bool = Field(default=False, description="Enable sparse values")
    
    # Performance Settings
    batch_size: int = Field(default=100, description="Batch size for operations")
    max_retries: int = Field(default=3, description="Max retries for operations")
    timeout: int = Field(default=30, description="Request timeout in seconds")
    
    @validator('dimension')
    def validate_dimension(cls, v):
        if v <= 0 or v > 20000:
            raise ValueError('Dimension must be between 1 and 20000')
        return v

class MetadataSchema(BaseModel):
    """Schema for metadata fields"""
    
    # Document Metadata
    document_id: str = Field(..., description="Unique document identifier")
    document_type: str = Field(..., description="Type of document")
    title: str = Field(..., description="Document title")
    authors: List[str] = Field(default_factory=list, description="Document authors")
    publication_date: Optional[datetime] = Field(default=None, description="Publication date")
    source: str = Field(..., description="Document source")
    url: Optional[str] = Field(default=None, description="Document URL")
    
    # Medical-specific Metadata
    medical_specialty: Optional[str] = Field(default=None, description="Medical specialty")
    condition: Optional[str] = Field(default=None, description="Medical condition")
    treatment: Optional[str] = Field(default=None, description="Treatment information")
    drug_names: List[str] = Field(default_factory=list, description="Mentioned drugs")
    icd_codes: List[str] = Field(default_factory=list, description="ICD codes")
    mesh_terms: List[str] = Field(default_factory=list, description="MeSH terms")
    
    # Content Metadata
    chunk_id: int = Field(..., description="Chunk identifier within document")
    chunk_text: str = Field(..., description="Original text chunk")
    chunk_size: int = Field(..., description="Size of text chunk")
    language: str = Field(default="en", description="Document language")
    
    # Quality Metadata
    confidence_score: float = Field(default=1.0, description="Content confidence score")
    relevance_score: Optional[float] = Field(default=None, description="Relevance score")
    quality_rating: Optional[int] = Field(default=None, description="Quality rating 1-5")
    
    # Processing Metadata
    processed_date: datetime = Field(default_factory=datetime.now, description="Processing date")
    embedding_model: str = Field(..., description="Model used for embedding")
    processing_version: str = Field(default="1.0", description="Processing pipeline version")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for Pinecone metadata"""
        data = self.dict()
        # Convert datetime to string for JSON serialization
        for key, value in data.items():
            if isinstance(value, datetime):
                data[key] = value.isoformat()
        return data

class SearchConfig(BaseModel):
    """Configuration for vector search operations"""
    
    # Basic Search Parameters
    top_k: int = Field(default=10, description="Number of results to return")
    include_metadata: bool = Field(default=True, description="Include metadata in results")
    include_values: bool = Field(default=False, description="Include vector values")
    
    # Filtering
    metadata_filters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata filters for search"
    )
    
    # Search Quality
    min_score: float = Field(default=0.0, description="Minimum similarity score")
    diversity_penalty: float = Field(default=0.0, description="Diversity penalty for results")
    
    # Reranking
    enable_reranking: bool = Field(default=True, description="Enable result reranking")
    rerank_model: str = Field(default="cross-encoder/ms-marco-MiniLM-L-6-v2", description="Reranking model")
    
    # Hybrid Search (if enabled)
    alpha: float = Field(default=0.75, description="Weight for dense vs sparse search")
    sparse_weight: float = Field(default=0.25, description="Weight for sparse component")

class PineconeConfig(BaseModel):
    """Main Pinecone configuration"""
    
    # API Configuration
    api_key: str = Field(..., description="Pinecone API key")
    environment: str = Field(..., description="Pinecone environment")
    
    # Default Settings
    default_metric: MetricType = Field(default=MetricType.COSINE, description="Default distance metric")
    default_pod_type: PodType = Field(default=PodType.S1_X1, description="Default pod type")
    
    # Connection Settings
    timeout: int = Field(default=30, description="Connection timeout")
    max_retries: int = Field(default=3, description="Maximum retry attempts")
    retry_delay: float = Field(default=1.0, description="Delay between retries")
    
    # Batch Processing
    batch_size: int = Field(default=100, description="Default batch size")
    max_batch_size: int = Field(default=1000, description="Maximum batch size")
    
    # Index Management
    auto_create_indexes: bool = Field(default=True, description="Auto-create missing indexes")
    delete_confirmation_required: bool = Field(default=True, description="Require confirmation for deletions")
    
    # Monitoring
    enable_metrics: bool = Field(default=True, description="Enable usage metrics")
    log_operations: bool = Field(default=True, description="Log database operations")

# Default index configurations
DEFAULT_INDEXES = {
    IndexType.MEDICAL_DOCUMENTS: IndexConfig(
        name="medical-documents",
        dimension=768,  # For clinical BERT embeddings
        metric=MetricType.COSINE,
        pod_type=PodType.S1_X2,
        replicas=1,
        metadata_config={
            "document_type": "string",
            "medical_specialty": "string",
            "condition": "string",
            "authors": "string[]",
            "publication_date": "string",
            "source": "string",
            "language": "string",
            "confidence_score": "float",
            "chunk_id": "int",
            "icd_codes": "string[]",
            "mesh_terms": "string[]"
        },
        batch_size=50
    ),
    
    IndexType.RESEARCH_PAPERS: IndexConfig(
        name="research-papers",
        dimension=768,  # For PubMed BERT embeddings
        metric=MetricType.COSINE,
        pod_type=PodType.S1_X1,
        replicas=1,
        metadata_config={
            "document_type": "string",
            "title": "string",
            "authors": "string[]",
            "publication_date": "string",
            "journal": "string",
            "doi": "string",
            "pmid": "string",
            "mesh_terms": "string[]",
            "keywords": "string[]",
            "abstract": "string",
            "full_text_available": "boolean",
            "citation_count": "int",
            "quality_rating": "int"
        },
        enable_hybrid_search=True,
        sparse_values_enabled=True
    ),
    
    IndexType.DRUG_INFORMATION: IndexConfig(
        name="drug-information",
        dimension=384,  # For sentence transformer embeddings
        metric=MetricType.COSINE,
        pod_type=PodType.S1_X1,
        replicas=1,
        metadata_config={
            "drug_name": "string",
            "generic_name": "string",
            "brand_names": "string[]",
            "drug_class": "string",
            "indication": "string",
            "mechanism": "string",
            "dosage_forms": "string[]",
            "contraindications": "string[]",
            "side_effects": "string[]",
            "interactions": "string[]",
            "fda_approved": "boolean",
            "approval_date": "string",
            "manufacturer": "string"
        },
        batch_size=100
    ),
    
    IndexType.CLINICAL_NOTES: IndexConfig(
        name="clinical-notes",
        dimension=768,
        metric=MetricType.COSINE,
        pod_type=PodType.S1_X1,
        replicas=1,
        metadata_config={
            "patient_id": "string",
            "note_type": "string",
            "physician": "string",
            "department": "string",
            "note_date": "string",
            "diagnosis": "string[]",
            "procedures": "string[]",
            "medications": "string[]",
            "vital_signs": "string",
            "lab_results": "string",
            "imaging_results": "string",
            "plan": "string"
        },
        batch_size=25  # Smaller batches for sensitive data
    ),
    
    IndexType.IMAGE_EMBEDDINGS: IndexConfig(
        name="image-embeddings",
        dimension=512,  # For vision model embeddings
        metric=MetricType.COSINE,
        pod_type=PodType.S1_X1,
        replicas=1,
        metadata_config={
            "image_id": "string",
            "image_type": "string",
            "modality": "string",
            "body_part": "string",
            "view": "string",
            "patient_age": "int",
            "patient_gender": "string",
            "findings": "string[]",
            "diagnosis": "string[]",
            "image_quality": "int",
            "file_format": "string",
            "image_size": "string",
            "acquisition_date": "string",
            "radiologist": "string"
        },
        batch_size=20
    ),
    
    IndexType.CONVERSATION_HISTORY: IndexConfig(
        name="conversation-history",
        dimension=384,
        metric=MetricType.COSINE,
        pod_type=PodType.S1_X1,
        replicas=1,
        metadata_config={
            "session_id": "string",
            "user_id": "string",
            "message_id": "string",
            "timestamp": "string",
            "message_type": "string",
            "intent": "string",
            "entities": "string[]",
            "response_quality": "float",
            "user_satisfaction": "int",
            "model_used": "string",
            "response_time": "float"
        },
        batch_size=200
    )
}

# Search configurations for different use cases
SEARCH_CONFIGS = {
    "medical_diagnosis": SearchConfig(
        top_k=15,
        min_score=0.75,
        metadata_filters={"document_type": "medical_guideline"},
        enable_reranking=True,
        diversity_penalty=0.1
    ),
    
    "drug_information": SearchConfig(
        top_k=10,
        min_score=0.8,
        metadata_filters={"fda_approved": True},
        enable_reranking=True
    ),
    
    "research_papers": SearchConfig(
        top_k=20,
        min_score=0.7,
        metadata_filters={"quality_rating": {"$gte": 3}},
        enable_reranking=True,
        diversity_penalty=0.2
    ),
    
    "clinical_context": SearchConfig(
        top_k=5,
        min_score=0.85,
        include_values=False,
        enable_reranking=False  # Fast retrieval for clinical context
    ),
    
    "image_analysis": SearchConfig(
        top_k=8,
        min_score=0.7,
        metadata_filters={"image_quality": {"$gte": 3}},
        enable_reranking=True
    ),
    
    "conversation_context": SearchConfig(
        top_k=10,
        min_score=0.6,
        metadata_filters={"message_type": {"$in": ["question", "answer"]}},
        enable_reranking=False
    )
}

class PineconeManager:
    """Manager for Pinecone configurations and operations"""
    
    def __init__(self, config: PineconeConfig):
        self.config = config
        self.indexes = DEFAULT_INDEXES.copy()
        self.search_configs = SEARCH_CONFIGS.copy()
    
    def get_index_config(self, index_type: IndexType) -> Optional[IndexConfig]:
        """Get configuration for a specific index"""
        return self.indexes.get(index_type)
    
    def get_search_config(self, search_type: str) -> Optional[SearchConfig]:
        """Get search configuration for a specific use case"""
        return self.search_configs.get(search_type)
    
    def add_index_config(self, index_type: IndexType, config: IndexConfig):
        """Add new index configuration"""
        self.indexes[index_type] = config
    
    def update_search_config(self, search_type: str, **kwargs):
        """Update search configuration"""
        if search_type in self.search_configs:
            for key, value in kwargs.items():
                if hasattr(self.search_configs[search_type], key):
                    setattr(self.search_configs[search_type], key, value)
    
    def get_metadata_schema(self, index_type: IndexType) -> Dict[str, str]:
        """Get metadata schema for an index"""
        index_config = self.get_index_config(index_type)
        return index_config.metadata_config if index_config else {}
    
    def validate_metadata(self, index_type: IndexType, metadata: Dict[str, Any]) -> bool:
        """Validate metadata against schema"""
        schema = self.get_metadata_schema(index_type)
        
        for field, value in metadata.items():
            if field in schema:
                expected_type = schema[field]
                # Add type validation logic here
                if expected_type == "string" and not isinstance(value, str):
                    return False
                elif expected_type == "int" and not isinstance(value, int):
                    return False
                elif expected_type == "float" and not isinstance(value, (int, float)):
                    return False
                elif expected_type == "boolean" and not isinstance(value, bool):
                    return False
                elif expected_type.endswith("[]") and not isinstance(value, list):
                    return False
        
        return True
    
    def get_index_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all indexes"""
        stats = {}
        for index_type, config in self.indexes.items():
            stats[index_type.value] = {
                "name": config.name,
                "dimension": config.dimension,
                "metric": config.metric.value,
                "pod_type": config.pod_type.value,
                "replicas": config.replicas,
                "shards": config.shards,
                "batch_size": config.batch_size,
                "metadata_fields": len(config.metadata_config)
            }
        return stats

# Default Pinecone configuration (to be overridden by environment variables)
DEFAULT_PINECONE_CONFIG = PineconeConfig(
    api_key="",  # Set via environment variable
    environment="",  # Set via environment variable
    timeout=30,
    max_retries=3,
    batch_size=100,
    auto_create_indexes=True,
    enable_metrics=True,
    log_operations=True
)

# Global Pinecone manager
pinecone_manager = PineconeManager(DEFAULT_PINECONE_CONFIG)

def get_index_config(index_type: IndexType) -> Optional[IndexConfig]:
    """Get index configuration"""
    return pinecone_manager.get_index_config(index_type)

def get_search_config(search_type: str) -> Optional[SearchConfig]:
    """Get search configuration"""
    return pinecone_manager.get_search_config(search_type)

def create_metadata_schema(
    document_id: str,
    document_type: str,
    title: str,
    source: str,
    chunk_id: int,
    chunk_text: str,
    embedding_model: str,
    **kwargs
) -> MetadataSchema:
    """Create a metadata schema instance"""
    return MetadataSchema(
        document_id=document_id,
        document_type=document_type,
        title=title,
        source=source,
        chunk_id=chunk_id,
        chunk_text=chunk_text,
        embedding_model=embedding_model,
        chunk_size=len(chunk_text),
        **kwargs
    )

if __name__ == "__main__":
    # Print index configurations
    print("Pinecone Index Configurations:")
    for index_type, config in DEFAULT_INDEXES.items():
        print(f"\n{index_type.value}:")
        print(f"  Name: {config.name}")
        print(f"  Dimension: {config.dimension}")
        print(f"  Metric: {config.metric.value}")
        print(f"  Pod Type: {config.pod_type.value}")
        print(f"  Metadata Fields: {len(config.metadata_config)}")
    
    print("\n\nSearch Configurations:")
    for search_type, config in SEARCH_CONFIGS.items():
        print(f"\n{search_type}:")
        print(f"  Top K: {config.top_k}")
        print(f"  Min Score: {config.min_score}")
        print(f"  Reranking: {config.enable_reranking}")
        print(f"  Filters: {config.metadata_filters}")
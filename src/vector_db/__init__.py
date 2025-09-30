"""
Vector Database Module for Medical Chatbot
Provides vector storage, retrieval, and semantic search capabilities
"""

from .pinecone_manager import PineconeManager, create_pinecone_manager
from .vector_store import VectorStore, VectorDocument, VectorSearchResult
from .retrieval import VectorRetrieval, RetrievalConfig, create_vector_retrieval
from .embeddings import EmbeddingGenerator, create_embedding_generator
from .indexing import DocumentIndexer, IndexingConfig, create_document_indexer

__all__ = [
    # Core classes
    'PineconeManager',
    'VectorStore', 
    'VectorRetrieval',
    'VectorDocument',
    'VectorSearchResult',
    'EmbeddingGenerator',
    'DocumentIndexer',
    
    # Configurations
    'RetrievalConfig',
    'IndexingConfig',
    
    # Factory functions
    'create_pinecone_manager',
    'create_vector_retrieval',
    'create_embedding_generator',
    'create_document_indexer',
]
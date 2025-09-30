"""
Pinecone Database Manager for Medical Chatbot
Handles Pinecone-specific operations, index management, and medical document storage
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Tuple
import json
from datetime import datetime
import backoff

try:
    import pinecone
    from pinecone import Pinecone, ServerlessSpec, PodSpec
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False
    pinecone = None
    Pinecone = None
    ServerlessSpec = None
    PodSpec = None

from config import (
    settings, pinecone_manager as config_manager, 
    IndexType, get_index_config, get_search_config
)
from .vector_store import VectorStore, VectorDocument, VectorResult
from ..utils.logger import get_logger
from ..utils.exceptions import VectorStoreError, ConfigurationError

logger = get_logger(__name__)

class PineconeVectorStore(VectorStore):
    """Pinecone implementation of VectorStore interface"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.client = None
        self.indexes = {}
        self.initialized = False
        
        # Performance tracking
        self.operation_stats = {
            'upserts': 0,
            'queries': 0,
            'deletes': 0,
            'errors': 0,
            'total_vectors': 0
        }
        
        if not PINECONE_AVAILABLE:
            raise ConfigurationError(
                "Pinecone package not available. Install with: pip install pinecone-client"
            )
    
    async def initialize(self):
        """Initialize Pinecone client and indexes"""
        try:
            if self.initialized:
                return
            
            self.logger.info("Initializing Pinecone vector store...")
            
            # Get configuration
            config = config_manager.config
            if not config.api_key:
                raise ConfigurationError("Pinecone API key not configured")
            
            # Initialize Pinecone client
            self.client = Pinecone(api_key=config.api_key)
            
            # Test connection
            await self._test_connection()
            
            # Initialize indexes
            await self._initialize_indexes()
            
            self.initialized = True
            self.logger.info("Pinecone vector store initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Pinecone initialization failed: {e}")
            raise VectorStoreError(f"Pinecone initialization failed: {e}")
    
    async def _test_connection(self):
        """Test Pinecone connection"""
        try:
            # List indexes to test connection
            indexes = self.client.list_indexes()
            self.logger.info(f"Pinecone connection test successful. Found {len(indexes)} indexes.")
        except Exception as e:
            raise VectorStoreError(f"Pinecone connection test failed: {e}")
    
    async def _initialize_indexes(self):
        """Initialize and cache index connections"""
        try:
            existing_indexes = [idx.name for idx in self.client.list_indexes()]
            
            for index_type, index_config in config_manager.indexes.items():
                index_name = index_config.name
                
                # Create index if it doesn't exist
                if index_name not in existing_indexes:
                    if config_manager.config.auto_create_indexes:
                        self.logger.info(f"Creating index: {index_name}")
                        await self._create_index_from_config(index_config)
                    else:
                        self.logger.warning(f"Index {index_name} does not exist and auto-creation is disabled")
                        continue
                
                # Connect to index
                try:
                    index = self.client.Index(index_name)
                    self.indexes[index_name] = index
                    self.logger.info(f"Connected to index: {index_name}")
                except Exception as e:
                    self.logger.error(f"Failed to connect to index {index_name}: {e}")
            
            self.logger.info(f"Initialized {len(self.indexes)} Pinecone indexes")
            
        except Exception as e:
            raise VectorStoreError(f"Index initialization failed: {e}")
    
    async def _create_index_from_config(self, index_config):
        """Create Pinecone index from configuration"""
        try:
            spec = ServerlessSpec(
                cloud='aws',
                region='us-east-1'  # Can be made configurable
            )
            
            self.client.create_index(
                name=index_config.name,
                dimension=index_config.dimension,
                metric=index_config.metric.value,
                spec=spec
            )
            
            # Wait for index to be ready
            timeout = 60  # 1 minute timeout
            start_time = time.time()
            
            while time.time() - start_time < timeout:
                try:
                    index_desc = self.client.describe_index(index_config.name)
                    if index_desc.status.ready:
                        break
                except:
                    pass
                await asyncio.sleep(2)
            
            self.logger.info(f"Successfully created index: {index_config.name}")
            
        except Exception as e:
            raise VectorStoreError(f"Failed to create index {index_config.name}: {e}")
    
    async def create_index(self, name: str, dimension: int, **kwargs) -> bool:
        """Create a new Pinecone index"""
        try:
            metric = kwargs.get('metric', 'cosine')
            cloud = kwargs.get('cloud', 'aws')
            region = kwargs.get('region', 'us-east-1')
            
            spec = ServerlessSpec(cloud=cloud, region=region)
            
            self.client.create_index(
                name=name,
                dimension=dimension,
                metric=metric,
                spec=spec
            )
            
            # Wait for index to be ready
            await self._wait_for_index_ready(name)
            
            # Connect to the new index
            self.indexes[name] = self.client.Index(name)
            
            self.logger.info(f"Successfully created and connected to index: {name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to create index {name}: {e}")
            return False
    
    async def _wait_for_index_ready(self, index_name: str, timeout: int = 120):
        """Wait for index to be ready"""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                desc = self.client.describe_index(index_name)
                if desc.status.ready:
                    return
            except Exception as e:
                self.logger.debug(f"Index {index_name} not ready yet: {e}")
            
            await asyncio.sleep(3)
        
        raise VectorStoreError(f"Index {index_name} not ready after {timeout} seconds")
    
    async def delete_index(self, name: str) -> bool:
        """Delete a Pinecone index"""
        try:
            if config_manager.config.delete_confirmation_required:
                self.logger.warning(f"Delete confirmation required for index: {name}")
                return False
            
            self.client.delete_index(name)
            
            # Remove from cache
            if name in self.indexes:
                del self.indexes[name]
            
            self.logger.info(f"Successfully deleted index: {name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to delete index {name}: {e}")
            return False
    
    async def list_indexes(self) -> List[str]:
        """List all Pinecone indexes"""
        try:
            indexes = self.client.list_indexes()
            return [idx.name for idx in indexes]
        except Exception as e:
            self.logger.error(f"Failed to list indexes: {e}")
            return []
    
    @backoff.on_exception(
        backoff.expo,
        Exception,
        max_tries=3,
        factor=2
    )
    async def upsert_documents(
        self,
        index_name: str,
        documents: List[VectorDocument],
        namespace: Optional[str] = None
    ) -> bool:
        """Insert or update documents in Pinecone"""
        try:
            if index_name not in self.indexes:
                raise VectorStoreError(f"Index {index_name} not available")
            
            index = self.indexes[index_name]
            
            # Prepare vectors for upsert
            vectors_to_upsert = []
            for doc in documents:
                vector_data = {
                    'id': doc.id,
                    'values': doc.vector,
                    'metadata': self._prepare_metadata_for_pinecone(doc.metadata)
                }
                
                if namespace:
                    vector_data['namespace'] = namespace
                
                vectors_to_upsert.append(vector_data)
            
            # Perform upsert in batches
            batch_size = min(100, config_manager.config.batch_size)
            total_upserted = 0
            
            for i in range(0, len(vectors_to_upsert), batch_size):
                batch = vectors_to_upsert[i:i + batch_size]
                
                try:
                    upsert_response = index.upsert(
                        vectors=batch,
                        namespace=namespace
                    )
                    
                    upserted_count = upsert_response.get('upserted_count', len(batch))
                    total_upserted += upserted_count
                    
                    self.logger.debug(f"Upserted batch {i//batch_size + 1}: {upserted_count} vectors")
                    
                except Exception as e:
                    self.logger.error(f"Batch upsert failed for batch {i//batch_size + 1}: {e}")
                    # Continue with next batch rather than failing entirely
                    continue
            
            # Update statistics
            self.operation_stats['upserts'] += 1
            self.operation_stats['total_vectors'] += total_upserted
            
            self.logger.info(f"Successfully upserted {total_upserted}/{len(documents)} documents to {index_name}")
            return total_upserted > 0
            
        except Exception as e:
            self.operation_stats['errors'] += 1
            self.logger.error(f"Failed to upsert documents to {index_name}: {e}")
            return False
    
    def _prepare_metadata_for_pinecone(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare metadata for Pinecone storage"""
        # Pinecone has limitations on metadata
        # - Values must be strings, numbers, booleans, or lists of strings
        # - Keys must be strings
        # - Total metadata size should be reasonable
        
        cleaned_metadata = {}
        
        for key, value in metadata.items():
            # Ensure key is string
            str_key = str(key)
            
            # Handle different value types
            if value is None:
                continue  # Skip None values
            elif isinstance(value, (str, int, float, bool)):
                cleaned_metadata[str_key] = value
            elif isinstance(value, list):
                # Convert list items to strings
                if value:  # Only if list is not empty
                    str_list = [str(item) for item in value if item is not None]
                    if str_list:  # Only if we have non-empty items
                        cleaned_metadata[str_key] = str_list
            elif isinstance(value, dict):
                # Convert dict to JSON string
                try:
                    cleaned_metadata[str_key] = json.dumps(value)
                except:
                    cleaned_metadata[str_key] = str(value)
            else:
                # Convert everything else to string
                cleaned_metadata[str_key] = str(value)
        
        # Ensure metadata isn't too large (Pinecone limit is ~40KB)
        metadata_str = json.dumps(cleaned_metadata)
        if len(metadata_str) > 35000:  # Leave some buffer
            # Truncate large text fields
            for key in ['content', 'text', 'chunk_text', 'description']:
                if key in cleaned_metadata and isinstance(cleaned_metadata[key], str):
                    if len(cleaned_metadata[key]) > 1000:
                        cleaned_metadata[key] = cleaned_metadata[key][:1000] + "..."
                        break
        
        return cleaned_metadata
    
    @backoff.on_exception(
        backoff.expo,
        Exception,
        max_tries=3,
        factor=2
    )
    async def search(
        self,
        index_name: str,
        query_vector: List[float],
        top_k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
        namespace: Optional[str] = None,
        include_metadata: bool = True,
        include_values: bool = False
    ) -> List[VectorResult]:
        """Search for similar vectors in Pinecone"""
        try:
            if index_name not in self.indexes:
                raise VectorStoreError(f"Index {index_name} not available")
            
            index = self.indexes[index_name]
            
            # Prepare query parameters
            query_params = {
                'vector': query_vector,
                'top_k': min(top_k, 10000),  # Pinecone limit
                'include_metadata': include_metadata,
                'include_values': include_values
            }
            
            if namespace:
                query_params['namespace'] = namespace
            
            if filter_metadata:
                query_params['filter'] = self._prepare_filter_for_pinecone(filter_metadata)
            
            # Perform query
            query_response = index.query(**query_params)
            
            # Convert to VectorResult objects
            results = []
            for match in query_response.get('matches', []):
                result = VectorResult(
                    id=match['id'],
                    score=match['score'],
                    metadata=match.get('metadata', {}),
                    vector=match.get('values') if include_values else None
                )
                results.append(result)
            
            # Update statistics
            self.operation_stats['queries'] += 1
            
            self.logger.debug(f"Search completed: {len(results)} results from {index_name}")
            return results
            
        except Exception as e:
            self.operation_stats['errors'] += 1
            self.logger.error(f"Search failed in {index_name}: {e}")
            return []
    
    def _prepare_filter_for_pinecone(self, filter_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare metadata filter for Pinecone query"""
        # Convert filter to Pinecone format
        # Pinecone supports: $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin
        
        if not filter_metadata:
            return {}
        
        pinecone_filter = {}
        
        for key, value in filter_metadata.items():
            if isinstance(value, dict):
                # Handle operators like {"$gte": 5}
                pinecone_filter[key] = value
            elif isinstance(value, list):
                # Convert list to $in operator
                pinecone_filter[key] = {"$in": value}
            else:
                # Simple equality
                pinecone_filter[key] = {"$eq": value}
        
    def _prepare_filter_for_pinecone(self, filter_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare metadata filter for Pinecone query"""
        # Convert filter to Pinecone format
        # Pinecone supports: $eq, $ne, $gt, $gte, $lt, $lte, $in, $nin
        
        if not filter_metadata:
            return {}
        
        pinecone_filter = {}
        
        for key, value in filter_metadata.items():
            if isinstance(value, dict):
                # Handle operators like {"$gte": 5}
                pinecone_filter[key] = value
            elif isinstance(value, list):
                # Convert list to $in operator
                pinecone_filter[key] = {"$in": value}
            else:
                # Simple equality
                pinecone_filter[key] = {"$eq": value}
        
        return pinecone_filter
    
    async def delete_documents(
        self,
        index_name: str,
        document_ids: List[str],
        namespace: Optional[str] = None
    ) -> bool:
        """Delete documents from Pinecone"""
        try:
            if index_name not in self.indexes:
                raise VectorStoreError(f"Index {index_name} not available")
            
            index = self.indexes[index_name]
            
            # Delete in batches
            batch_size = min(1000, config_manager.config.batch_size * 10)  # Larger batches for deletes
            total_deleted = 0
            
            for i in range(0, len(document_ids), batch_size):
                batch_ids = document_ids[i:i + batch_size]
                
                try:
                    delete_response = index.delete(
                        ids=batch_ids,
                        namespace=namespace
                    )
                    total_deleted += len(batch_ids)
                    
                    self.logger.debug(f"Deleted batch {i//batch_size + 1}: {len(batch_ids)} documents")
                    
                except Exception as e:
                    self.logger.error(f"Batch delete failed for batch {i//batch_size + 1}: {e}")
                    continue
            
            # Update statistics
            self.operation_stats['deletes'] += 1
            
            self.logger.info(f"Successfully deleted {total_deleted}/{len(document_ids)} documents from {index_name}")
            return total_deleted > 0
            
        except Exception as e:
            self.operation_stats['errors'] += 1
            self.logger.error(f"Failed to delete documents from {index_name}: {e}")
            return False
    
    async def get_index_stats(self, index_name: str) -> Dict[str, Any]:
        """Get statistics for a Pinecone index"""
        try:
            if index_name not in self.indexes:
                return {"error": f"Index {index_name} not available"}
            
            index = self.indexes[index_name]
            
            # Get index description and stats
            desc = self.client.describe_index(index_name)
            stats = index.describe_index_stats()
            
            return {
                'index_name': index_name,
                'dimension': desc.dimension,
                'metric': desc.metric,
                'status': desc.status.ready,
                'total_vector_count': stats.get('total_vector_count', 0),
                'index_fullness': stats.get('index_fullness', 0.0),
                'namespaces': stats.get('namespaces', {}),
                'pod_type': getattr(desc.spec, 'pod_type', 'serverless'),
                'replicas': getattr(desc.spec, 'replicas', 1)
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get stats for {index_name}: {e}")
            return {"error": str(e)}
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on Pinecone"""
        try:
            health_status = {
                'status': 'healthy',
                'client_initialized': self.initialized,
                'available_indexes': len(self.indexes),
                'operation_stats': self.operation_stats.copy(),
                'indexes_health': {}
            }
            
            # Check each index
            unhealthy_indexes = []
            for index_name in self.indexes.keys():
                try:
                    stats = await self.get_index_stats(index_name)
                    if 'error' in stats:
                        unhealthy_indexes.append(index_name)
                        health_status['indexes_health'][index_name] = 'unhealthy'
                    else:
                        health_status['indexes_health'][index_name] = 'healthy'
                except Exception as e:
                    unhealthy_indexes.append(index_name)
                    health_status['indexes_health'][index_name] = f'error: {str(e)}'
            
            if unhealthy_indexes:
                health_status['status'] = 'degraded'
                health_status['unhealthy_indexes'] = unhealthy_indexes
            
            return health_status
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'client_initialized': self.initialized
            }
    
    async def close(self):
        """Close Pinecone connections"""
        try:
            self.indexes.clear()
            self.client = None
            self.initialized = False
            self.logger.info("Pinecone vector store closed")
        except Exception as e:
            self.logger.error(f"Error closing Pinecone: {e}")

# Global Pinecone instance
_pinecone_store = None

async def get_pinecone_store() -> PineconeVectorStore:
    """Get or create global Pinecone store instance"""
    global _pinecone_store
    if _pinecone_store is None:
        _pinecone_store = PineconeVectorStore()
        await _pinecone_store.initialize()
    return _pinecone_store

# Utility functions
async def test_pinecone_connection() -> bool:
    """Test Pinecone connection and basic operations"""
    try:
        store = await get_pinecone_store()
        
        # Test health check
        health = await store.health_check()
        print(f"Pinecone health: {health['status']}")
        
        # Test list indexes
        indexes = await store.list_indexes()
        print(f"Available indexes: {indexes}")
        
        return health['status'] in ['healthy', 'degraded']
        
    except Exception as e:
        print(f"Pinecone test failed: {e}")
        return False

async def create_medical_indexes() -> bool:
    """Create all required medical indexes"""
    try:
        store = await get_pinecone_store()
        
        # Get index configurations
        medical_indexes = {
            'medical-documents': 768,
            'research-papers': 768,
            'drug-information': 384,
            'clinical-notes': 768,
            'image-embeddings': 512
        }
        
        created_indexes = []
        for index_name, dimension in medical_indexes.items():
            try:
                success = await store.create_index(
                    name=index_name,
                    dimension=dimension,
                    metric='cosine'
                )
                if success:
                    created_indexes.append(index_name)
                    print(f"Created index: {index_name}")
                else:
                    print(f"Failed to create index: {index_name}")
            except Exception as e:
                print(f"Error creating {index_name}: {e}")
        
        print(f"Successfully created {len(created_indexes)} indexes")
        return len(created_indexes) > 0
        
    except Exception as e:
        print(f"Failed to create medical indexes: {e}")
        return False

if __name__ == "__main__":
    # Test Pinecone manager
    async def main():
        print("Testing Pinecone Manager...")
        
        # Test connection
        connection_ok = await test_pinecone_connection()
        print(f"Connection test: {'PASSED' if connection_ok else 'FAILED'}")
        
        if connection_ok:
            # Test creating indexes (commented out to avoid accidental creation)
            # create_ok = await create_medical_indexes()
            # print(f"Index creation test: {'PASSED' if create_ok else 'FAILED'}")
            pass
    
    # Run test
    # asyncio.run(main())
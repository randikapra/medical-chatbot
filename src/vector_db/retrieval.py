"""
Medical Document Retrieval System for Medical Chatbot
Handles semantic search, context-aware retrieval, and medical document ranking
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json

from config import (
    settings, get_search_config, IndexType, 
    model_config_manager, get_model_config
)
from .pinecone_manager import get_pinecone_store
from .vector_store import VectorStoreManager, VectorResult
from ..core.memory_manager import ConversationContext
from ..core.query_processor import QueryType, ParsedQuery
from ..data.embeddings import EmbeddingGenerator
from ..utils.logger import get_logger
from ..utils.exceptions import RetrievalError

logger = get_logger(__name__)

@dataclass
class RetrievalResult:
    """Enhanced retrieval result with medical context"""
    id: str
    content: str
    score: float
    document_type: str
    title: str
    authors: List[str]
    source: str
    publication_date: Optional[str]
    medical_specialty: Optional[str]
    icd_codes: List[str]
    mesh_terms: List[str]
    relevance_score: float
    context_match: float
    recency_score: float
    authority_score: float
    final_score: float
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API responses"""
        return {
            'id': self.id,
            'content': self.content[:500] + "..." if len(self.content) > 500 else self.content,
            'score': self.score,
            'document_type': self.document_type,
            'title': self.title,
            'authors': self.authors,
            'source': self.source,
            'publication_date': self.publication_date,
            'medical_specialty': self.medical_specialty,
            'icd_codes': self.icd_codes,
            'mesh_terms': self.mesh_terms,
            'relevance_score': self.relevance_score,
            'context_match': self.context_match,
            'recency_score': self.recency_score,
            'authority_score': self.authority_score,
            'final_score': self.final_score,
            'metadata': {k: v for k, v in self.metadata.items() if k not in ['chunk_text', 'full_content']}
        }

class MedicalDocumentRanker:
    """Ranks medical documents based on multiple factors"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Scoring weights
        self.weights = {
            'relevance': 0.4,      # Semantic similarity
            'authority': 0.25,     # Source credibility
            'recency': 0.15,       # Publication recency
            'context_match': 0.2   # Context relevance
        }
        
        # Authority scores for different sources
        self.source_authority = {
            'pubmed': 0.9,
            'nejm': 1.0,
            'lancet': 1.0,
            'bmj': 0.95,
            'jama': 0.95,
            'cochrane': 1.0,
            'who': 0.9,
            'cdc': 0.85,
            'fda': 0.8,
            'mayo_clinic': 0.7,
            'webmd': 0.4,
            'wikipedia': 0.3,
            'unknown': 0.5
        }
    
    def rank_results(
        self, 
        results: List[VectorResult], 
        query_context: Dict[str, Any]
    ) -> List[RetrievalResult]:
        """Rank and enhance vector search results"""
        try:
            enhanced_results = []
            
            for result in results:
                enhanced = self._enhance_result(result, query_context)
                if enhanced:
                    enhanced_results.append(enhanced)
            
            # Sort by final score
            enhanced_results.sort(key=lambda x: x.final_score, reverse=True)
            
            return enhanced_results
            
        except Exception as e:
            self.logger.error(f"Result ranking failed: {e}")
            return []
    
    def _enhance_result(self, result: VectorResult, query_context: Dict[str, Any]) -> Optional[RetrievalResult]:
        """Enhance a single result with additional scoring"""
        try:
            metadata = result.metadata
            
            # Extract metadata fields
            content = metadata.get('chunk_text', metadata.get('content', ''))
            title = metadata.get('title', 'Unknown Document')
            authors = metadata.get('authors', [])
            source = metadata.get('source', 'unknown').lower()
            publication_date = metadata.get('publication_date')
            medical_specialty = metadata.get('medical_specialty')
            icd_codes = metadata.get('icd_codes', [])
            mesh_terms = metadata.get('mesh_terms', [])
            document_type = metadata.get('document_type', 'medical_document')
            
            # Calculate individual scores
            relevance_score = result.score
            authority_score = self._calculate_authority_score(source, authors)
            recency_score = self._calculate_recency_score(publication_date)
            context_match = self._calculate_context_match(metadata, query_context)
            
            # Calculate final weighted score
            final_score = (
                relevance_score * self.weights['relevance'] +
                authority_score * self.weights['authority'] +
                recency_score * self.weights['recency'] +
                context_match * self.weights['context_match']
            )
            
            return RetrievalResult(
                id=result.id,
                content=content,
                score=result.score,
                document_type=document_type,
                title=title,
                authors=authors if isinstance(authors, list) else [authors] if authors else [],
                source=source,
                publication_date=publication_date,
                medical_specialty=medical_specialty,
                icd_codes=icd_codes if isinstance(icd_codes, list) else [],
                mesh_terms=mesh_terms if isinstance(mesh_terms, list) else [],
                relevance_score=relevance_score,
                context_match=context_match,
                recency_score=recency_score,
                authority_score=authority_score,
                final_score=final_score,
                metadata=metadata
            )
            
        except Exception as e:
            self.logger.error(f"Failed to enhance result {result.id}: {e}")
            return None
    
    def _calculate_authority_score(self, source: str, authors: List[str]) -> float:
        """Calculate authority score based on source and authors"""
        try:
            # Base authority from source
            base_score = self.source_authority.get(source, 0.5)
            
            # Boost for multiple authors (indicates peer review)
            if isinstance(authors, list) and len(authors) > 1:
                base_score += min(0.1, len(authors) * 0.02)
            
            # Boost for known medical institutions
            medical_institutions = [
                'mayo', 'cleveland', 'johns hopkins', 'harvard', 'stanford', 
                'nih', 'cdc', 'who', 'fda'
            ]
            
            source_lower = source.lower()
            for institution in medical_institutions:
                if institution in source_lower:
                    base_score += 0.1
                    break
            
            return min(1.0, base_score)
            
        except Exception:
            return 0.5
    
    def _calculate_recency_score(self, publication_date: Optional[str]) -> float:
        """Calculate recency score based on publication date"""
        try:
            if not publication_date:
                return 0.5  # Neutral score for unknown dates
            
            # Parse publication date
            try:
                if len(publication_date) == 4:  # Year only
                    pub_year = int(publication_date)
                    pub_date = datetime(pub_year, 1, 1)
                else:
                    pub_date = datetime.fromisoformat(publication_date.replace('Z', '+00:00'))
            except:
                return 0.5
            
            # Calculate age in years
            current_date = datetime.now()
            age_years = (current_date - pub_date).days / 365.25
            
            # Scoring based on age
            if age_years <= 1:
                return 1.0  # Very recent
            elif age_years <= 3:
                return 0.9  # Recent
            elif age_years <= 5:
                return 0.8  # Moderately recent
            elif age_years <= 10:
                return 0.6  # Somewhat dated
            else:
                return 0.3  # Old
                
        except Exception:
            return 0.5
    
    def _calculate_context_match(self, metadata: Dict[str, Any], query_context: Dict[str, Any]) -> float:
        """Calculate how well the document matches the query context"""
        try:
            context_score = 0.0
            
            # Match query type
            query_type = query_context.get('query_type', '')
            document_type = metadata.get('document_type', '')
            
            if query_type == 'drug_information' and 'drug' in document_type:
                context_score += 0.3
            elif query_type == 'medical_diagnosis' and 'clinical' in document_type:
                context_score += 0.3
            elif query_type == 'research' and 'research' in document_type:
                context_score += 0.3
            
            # Match medical specialty
            query_specialty = query_context.get('medical_specialty', '').lower()
            doc_specialty = metadata.get('medical_specialty', '').lower()
            
            if query_specialty and doc_specialty and query_specialty in doc_specialty:
                context_score += 0.2
            
            # Match entities/keywords
            query_entities = query_context.get('entities', [])
            doc_mesh_terms = metadata.get('mesh_terms', [])
            
            if query_entities and doc_mesh_terms:
                entity_matches = sum(
                    1 for entity in query_entities 
                    if any(entity.lower() in term.lower() for term in doc_mesh_terms)
                )
                context_score += min(0.3, entity_matches * 0.1)
            
            # Match conversation topics
            conversation_topics = query_context.get('conversation_topics', [])
            if conversation_topics:
                content = metadata.get('chunk_text', '').lower()
                topic_matches = sum(
                    1 for topic in conversation_topics 
                    if topic.lower() in content
                )
                context_score += min(0.2, topic_matches * 0.05)
            
            return min(1.0, context_score + 0.5)  # Base score of 0.5
            
        except Exception:
            return 0.5

class VectorRetrieval:
    """Main retrieval system for medical documents"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.vector_store_manager = None
        self.embedding_generator = None
        self.ranker = MedicalDocumentRanker()
        
        # Caching
        self.cache = {}
        self.cache_ttl = settings.cache_ttl
        self.max_cache_size = 1000
        
        # Performance tracking
        self.retrieval_stats = {
            'total_queries': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'average_retrieval_time': 0.0,
            'average_results_count': 0.0
        }
    
    async def initialize(self):
        """Initialize the retrieval system"""
        try:
            self.logger.info("Initializing vector retrieval system...")
            
            # Initialize vector store
            pinecone_store = await get_pinecone_store()
            self.vector_store_manager = VectorStoreManager(pinecone_store)
            await self.vector_store_manager.initialize()
            
            # Initialize embedding generator
            self.embedding_generator = EmbeddingGenerator()
            await self.embedding_generator.initialize()
            
            self.logger.info("Vector retrieval system initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize vector retrieval: {e}")
            raise RetrievalError(f"Retrieval initialization failed: {e}")
    
    async def retrieve(
        self,
        query: str,
        query_type: QueryType = QueryType.GENERAL_QUESTION,
        top_k: int = 10,
        context: Optional[ConversationContext] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """Retrieve relevant medical documents"""
        start_time = time.time()
        
        try:
            self.logger.debug(f"Retrieving documents for query: '{query[:100]}...'")
            
            # Prepare query context
            query_context = await self._prepare_query_context(query, query_type, context)
            
            # Generate query embedding
            query_embedding = await self.embedding_generator.generate_embedding(
                text=query,
                model_type='medical'
            )
            
            # Determine document types to search
            document_types = self._get_document_types_for_query(query_type)
            
            # Prepare search filters
            search_filters = await self._prepare_search_filters(query_context, filters)
            
            # Search vector database
            vector_results = await self.vector_store_manager.search_medical_documents(
                query_vector=query_embedding,
                document_types=document_types,
                top_k=min(top_k * 2, 50),  # Get more results for re-ranking
                filters=search_filters
            )
            
            # Rank and enhance results
            enhanced_results = self.ranker.rank_results(vector_results, query_context)
            
            # Apply post-processing filters
            filtered_results = await self._post_process_results(
                enhanced_results, query_context, top_k
            )
            
            # Update statistics
            retrieval_time = time.time() - start_time
            self._update_stats(retrieval_time, len(filtered_results))
            
            self.logger.info(f"Retrieved {len(filtered_results)} documents in {retrieval_time:.2f}s")
            return filtered_results
            
        except Exception as e:
            retrieval_time = time.time() - start_time
            self._update_stats(retrieval_time, 0)
            self.logger.error(f"Document retrieval failed: {e}")
            return []
    
    async def retrieve_with_cache(
        self,
        query: str,
        query_type: QueryType = QueryType.GENERAL_QUESTION,
        top_k: int = 10,
        context: Optional[ConversationContext] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """Retrieve with caching support"""
        if not settings.enable_caching:
            return await self.retrieve(query, query_type, top_k, context, filters)
        
        # Generate cache key
        cache_key = self._generate_cache_key(query, query_type, top_k, filters)
        
        # Check cache
        cached_result = self._get_from_cache(cache_key)
        if cached_result:
            self.retrieval_stats['cache_hits'] += 1
            self.logger.debug(f"Cache hit for query: '{query[:50]}...'")
            return cached_result
        
        # Retrieve and cache
        results = await self.retrieve(query, query_type, top_k, context, filters)
        self._add_to_cache(cache_key, results)
        self.retrieval_stats['cache_misses'] += 1
        
        return results
    
    async def _prepare_query_context(
        self, 
        query: str, 
        query_type: QueryType, 
        context: Optional[ConversationContext]
    ) -> Dict[str, Any]:
        """Prepare context for query processing"""
        query_context = {
            'query': query,
            'query_type': query_type.value,
            'timestamp': datetime.now().isoformat()
        }
        
        # Add conversation context
        if context:
            query_context.update({
                'conversation_topics': context.current_topics,
                'recent_entities': self._extract_entities_from_context(context),
                'session_duration': (datetime.now() - context.session_start).total_seconds()
            })
        
        # Extract entities from current query (simplified)
        entities = self._extract_entities_from_query(query)
        query_context['entities'] = entities
        
        return query_context
    
    def _extract_entities_from_context(self, context: ConversationContext) -> List[str]:
        """Extract entities from conversation context"""
        entities = []
        
        # Get entities from recent messages
        for message in context.messages[-3:]:
            # This is simplified - in production you'd use the NER system
            content = message.content.lower()
            
            # Simple keyword extraction
            medical_keywords = [
                'diabetes', 'hypertension', 'cancer', 'heart', 'lung', 'kidney',
                'medication', 'treatment', 'symptoms', 'diagnosis', 'pain'
            ]
            
            for keyword in medical_keywords:
                if keyword in content and keyword not in entities:
                    entities.append(keyword)
        
        return entities[:10]  # Limit to prevent noise
    
    def _extract_entities_from_query(self, query: str) -> List[str]:
        """Extract entities from current query (simplified)"""
        # This is a simplified version - in production you'd use the NER from query_processor
        entities = []
        query_lower = query.lower()
        
        medical_terms = [
            'diabetes', 'hypertension', 'cancer', 'heart disease', 'stroke',
            'pneumonia', 'asthma', 'copd', 'arthritis', 'depression', 'anxiety',
            'medication', 'treatment', 'symptoms', 'diagnosis', 'therapy'
        ]
        
        for term in medical_terms:
            if term in query_lower:
                entities.append(term)
        
        return entities
    
    def _get_document_types_for_query(self, query_type: QueryType) -> List[str]:
        """Determine which document types to search based on query type"""
        type_mapping = {
            QueryType.MEDICAL_DIAGNOSIS: ['clinical_guideline', 'research_paper', 'medical_textbook'],
            QueryType.DRUG_INFORMATION: ['drug_information', 'clinical_guideline'],
            QueryType.SYMPTOM_INQUIRY: ['clinical_guideline', 'medical_textbook'],
            QueryType.TREATMENT: ['clinical_guideline', 'research_paper'],
            QueryType.EMERGENCY: ['clinical_guideline', 'emergency_protocol'],
            QueryType.IMAGE_ANALYSIS: ['image_report', 'clinical_guideline'],
            QueryType.GENERAL_QUESTION: None  # Search all types
        }
        
        return type_mapping.get(query_type)
    
    async def _prepare_search_filters(
        self, 
        query_context: Dict[str, Any], 
        additional_filters: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Prepare search filters based on context"""
        filters = {}
        
        # Add query type filters
        query_type = query_context.get('query_type')
        if query_type == 'emergency':
            filters['priority'] = {'$eq': 'high'}
        
        # Add recency filters for certain query types
        if query_type in ['drug_information', 'treatment']:
            # Prefer documents from last 10 years
            cutoff_year = datetime.now().year - 10
            filters['publication_year'] = {'$gte': cutoff_year}
        
        # Add entity-based filters
        entities = query_context.get('entities', [])
        if entities:
            # This is simplified - you might want more sophisticated entity matching
            filters['mesh_terms'] = {'$in': entities}
        
        # Merge additional filters
        if additional_filters:
            filters.update(additional_filters)
        
        return filters if filters else None
    
    async def _post_process_results(
        self, 
        results: List[RetrievalResult], 
        query_context: Dict[str, Any], 
        top_k: int
    ) -> List[RetrievalResult]:
        """Post-process and filter results"""
        try:
            # Remove duplicates (same document, different chunks)
            deduplicated = self._deduplicate_results(results)
            
            # Apply minimum score threshold
            min_score = 0.6  # Can be made configurable
            filtered = [r for r in deduplicated if r.final_score >= min_score]
            
            # Ensure diversity in results
            diverse_results = self._ensure_result_diversity(filtered)
            
            # Return top K results
            return diverse_results[:top_k]
            
        except Exception as e:
            self.logger.error(f"Post-processing failed: {e}")
            return results[:top_k]
    
    def _deduplicate_results(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Remove duplicate documents while keeping the best scoring chunks"""
        seen_docs = {}
        
        for result in results:
            doc_id = result.metadata.get('document_id', result.id)
            
            if doc_id not in seen_docs or result.final_score > seen_docs[doc_id].final_score:
                seen_docs[doc_id] = result
        
        return list(seen_docs.values())
    
    def _ensure_result_diversity(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """Ensure diversity in results by avoiding too many from the same source"""
        if len(results) <= 3:
            return results
        
        diverse_results = []
        source_counts = {}
        max_per_source = max(1, len(results) // 3)  # Max 1/3 from same source
        
        # Sort by score to prioritize best results
        sorted_results = sorted(results, key=lambda x: x.final_score, reverse=True)
        
        for result in sorted_results:
            source = result.source
            current_count = source_counts.get(source, 0)
            
            if current_count < max_per_source:
                diverse_results.append(result)
                source_counts[source] = current_count + 1
        
        # If we need more results, add remaining ones
        if len(diverse_results) < len(results):
            remaining = [r for r in sorted_results if r not in diverse_results]
            diverse_results.extend(remaining[:len(results) - len(diverse_results)])
        
        return diverse_results
    
    def _generate_cache_key(
        self, 
        query: str, 
        query_type: QueryType, 
        top_k: int, 
        filters: Optional[Dict[str, Any]]
    ) -> str:
        """Generate cache key for query"""
        cache_data = {
            'query': query.lower().strip(),
            'query_type': query_type.value,
            'top_k': top_k,
            'filters': filters or {}
        }
        
        cache_string = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_string.encode()).hexdigest()
    
    def _get_from_cache(self, cache_key: str) -> Optional[List[RetrievalResult]]:
        """Get results from cache"""
        if cache_key in self.cache:
            cached_data = self.cache[cache_key]
            
            # Check if cache entry is still valid
            if time.time() - cached_data['timestamp'] < self.cache_ttl:
                return cached_data['results']
            else:
                # Remove expired entry
                del self.cache[cache_key]
        
        return None
    
    def _add_to_cache(self, cache_key: str, results: List[RetrievalResult]):
        """Add results to cache"""
        # Clean cache if it's getting too large
        if len(self.cache) >= self.max_cache_size:
            self._cleanup_cache()
        
        self.cache[cache_key] = {
            'results': results,
            'timestamp': time.time()
        }
    
    def _cleanup_cache(self):
        """Remove oldest cache entries"""
        if not self.cache:
            return
        
        # Remove oldest 25% of entries
        sorted_entries = sorted(
            self.cache.items(), 
            key=lambda x: x[1]['timestamp']
        )
        
        entries_to_remove = len(sorted_entries) // 4
        for i in range(entries_to_remove):
            del self.cache[sorted_entries[i][0]]
    
    def _update_stats(self, retrieval_time: float, result_count: int):
        """Update retrieval statistics"""
        self.retrieval_stats['total_queries'] += 1
        
        # Update average retrieval time
        total = self.retrieval_stats['total_queries']
        current_avg = self.retrieval_stats['average_retrieval_time']
        self.retrieval_stats['average_retrieval_time'] = (
            (current_avg * (total - 1) + retrieval_time) / total
        )
        
        # Update average results count
        current_avg_results = self.retrieval_stats['average_results_count']
        self.retrieval_stats['average_results_count'] = (
            (current_avg_results * (total - 1) + result_count) / total
        )
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get retrieval statistics"""
        cache_hit_rate = 0.0
        total_cache_requests = self.retrieval_stats['cache_hits'] + self.retrieval_stats['cache_misses']
        
        if total_cache_requests > 0:
            cache_hit_rate = self.retrieval_stats['cache_hits'] / total_cache_requests
        
        return {
            **self.retrieval_stats,
            'cache_hit_rate': cache_hit_rate,
            'cache_size': len(self.cache),
            'cache_max_size': self.max_cache_size
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on retrieval system"""
        try:
            health_status = {
                'status': 'healthy',
                'components': {}
            }
            
            # Check vector store
            if self.vector_store_manager:
                vector_health = await self.vector_store_manager.health_check()
                health_status['components']['vector_store'] = vector_health.get('status', 'unknown')
            else:
                health_status['components']['vector_store'] = 'not_initialized'
            
            # Check embedding generator
            if self.embedding_generator:
                embed_health = await self.embedding_generator.health_check()
                health_status['components']['embedding_generator'] = embed_health.get('status', 'unknown')
            else:
                health_status['components']['embedding_generator'] = 'not_initialized'
            
            # Check overall status
            component_statuses = list(health_status['components'].values())
            if 'not_initialized' in component_statuses:
                health_status['status'] = 'not_ready'
            elif any(status in ['unhealthy', 'error'] for status in component_statuses):
                health_status['status'] = 'degraded'
            
            health_status['statistics'] = self.get_retrieval_stats()
            
            return health_status
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e)
            }
    
    async def close(self):
        """Close retrieval system and cleanup resources"""
        try:
            if self.vector_store_manager:
                await self.vector_store_manager.close()
            
            if self.embedding_generator:
                await self.embedding_generator.close()
            
            self.cache.clear()
            self.logger.info("Vector retrieval system closed")
            
        except Exception as e:
            self.logger.error(f"Error closing retrieval system: {e}")

# Global retrieval instance
_retrieval_system = None

async def get_retrieval_system() -> VectorRetrieval:
    """Get or create global retrieval system instance"""
    global _retrieval_system
    if _retrieval_system is None:
        _retrieval_system = VectorRetrieval()
        await _retrieval_system.initialize()
    return _retrieval_system

# Utility functions for medical document search
async def search_medical_literature(
    query: str,
    specialty: str = None,
    max_results: int = 10,
    min_year: int = None
) -> List[RetrievalResult]:
    """Search medical literature with filters"""
    try:
        retrieval_system = await get_retrieval_system()
        
        filters = {}
        if specialty:
            filters['medical_specialty'] = {'$eq': specialty}
        if min_year:
            filters['publication_year'] = {'$gte': min_year}
        
        results = await retrieval_system.retrieve(
            query=query,
            query_type=QueryType.GENERAL_QUESTION,
            top_k=max_results,
            filters=filters
        )
        
        return results
        
    except Exception as e:
        logger.error(f"Medical literature search failed: {e}")
        return []

async def search_drug_information(
    drug_name: str,
    information_type: str = "general"
) -> List[RetrievalResult]:
    """Search for drug information"""
    try:
        retrieval_system = await get_retrieval_system()
        
        # Prepare drug-specific query
        if information_type == "interactions":
            query = f"{drug_name} drug interactions contraindications"
        elif information_type == "side_effects":
            query = f"{drug_name} side effects adverse reactions"
        elif information_type == "dosage":
            query = f"{drug_name} dosage administration"
        else:
            query = f"{drug_name} indication mechanism action"
        
        results = await retrieval_system.retrieve(
            query=query,
            query_type=QueryType.DRUG_INFORMATION,
            top_k=15,
            filters={'document_type': {'$eq': 'drug_information'}}
        )
        
        return results
        
    except Exception as e:
        logger.error(f"Drug information search failed: {e}")
        return []

async def search_clinical_guidelines(
    condition: str,
    guideline_type: str = "treatment"
) -> List[RetrievalResult]:
    """Search for clinical guidelines"""
    try:
        retrieval_system = await get_retrieval_system()
        
        query = f"{condition} {guideline_type} clinical guidelines recommendations"
        
        filters = {
            'document_type': {'$eq': 'clinical_guideline'},
            'publication_year': {'$gte': datetime.now().year - 5}  # Last 5 years
        }
        
        results = await retrieval_system.retrieve(
            query=query,
            query_type=QueryType.MEDICAL_DIAGNOSIS,
            top_k=10,
            filters=filters
        )
        
        return results
        
    except Exception as e:
        logger.error(f"Clinical guidelines search failed: {e}")
        return []

if __name__ == "__main__":
    # Test retrieval system
    async def test_retrieval():
        print("Testing Vector Retrieval System...")
        
        try:
            # Initialize retrieval system
            retrieval_system = VectorRetrieval()
            await retrieval_system.initialize()
            
            # Test health check
            health = await retrieval_system.health_check()
            print(f"Health status: {health['status']}")
            
            # Test basic retrieval
            results = await retrieval_system.retrieve(
                query="What are the symptoms of diabetes?",
                query_type=QueryType.MEDICAL_DIAGNOSIS,
                top_k=5
            )
            
            print(f"Retrieved {len(results)} results")
            for i, result in enumerate(results[:3], 1):
                print(f"{i}. {result.title[:100]}...")
                print(f"   Score: {result.final_score:.3f}")
                print(f"   Source: {result.source}")
            
            # Test caching
            cached_results = await retrieval_system.retrieve_with_cache(
                query="What are the symptoms of diabetes?",
                query_type=QueryType.MEDICAL_DIAGNOSIS,
                top_k=5
            )
            
            print(f"Cached retrieval returned {len(cached_results)} results")
            
            # Test utility functions
            drug_results = await search_drug_information("metformin", "side_effects")
            print(f"Drug search returned {len(drug_results)} results")
            
            guideline_results = await search_clinical_guidelines("hypertension", "treatment")
            print(f"Guidelines search returned {len(guideline_results)} results")
            
            # Get statistics
            stats = retrieval_system.get_retrieval_stats()
            print(f"Retrieval statistics: {stats}")
            
            await retrieval_system.close()
            print("Test completed successfully")
            
        except Exception as e:
            print(f"Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run test
    # asyncio.run(test_retrieval())
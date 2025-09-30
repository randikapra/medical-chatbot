"""
Search Router for Medical Chatbot
Orchestrates web search and medical database integration with intelligent routing
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field
from enum import Enum
import json
from datetime import datetime

from config import (
    api_config_manager, get_search_api_config, get_medical_api_config,
    SearchProvider, MedicalDatabase, select_search_api_for_query,
    select_medical_api_for_query, settings
)
from .web_search import WebSearchClient
from .medical_apis import MedicalAPIClient
from ..utils.logger import get_logger
from ..utils.exceptions import SearchError

logger = get_logger(__name__)

class SearchType(str, Enum):
    GENERAL_WEB = "general_web"
    MEDICAL_WEB = "medical_web"
    MEDICAL_DATABASE = "medical_database"
    HYBRID = "hybrid"
    EMERGENCY = "emergency"

@dataclass
class SearchQuery:
    """Represents a search query with metadata"""
    query: str
    search_type: SearchType = SearchType.GENERAL_WEB
    query_type: str = "general"
    max_results: int = 10
    time_filter: Optional[str] = None  # "day", "week", "month", "year"
    domain_filter: List[str] = field(default_factory=list)
    language: str = "en"
    region: str = "US"
    priority: str = "normal"
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class SearchResult:
    """Represents a search result with metadata"""
    title: str
    url: str
    snippet: str
    source: str
    relevance_score: float = 0.0
    publication_date: Optional[str] = None
    domain: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    result_type: str = "web"  # web, academic, news, database
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'title': self.title,
            'url': self.url,
            'snippet': self.snippet,
            'source': self.source,
            'relevance_score': self.relevance_score,
            'publication_date': self.publication_date,
            'domain': self.domain,
            'authors': self.authors,
            'result_type': self.result_type,
            'metadata': self.metadata
        }

@dataclass
class SearchResponse:
    """Complete search response with aggregated results"""
    results: List[SearchResult] = field(default_factory=list)
    total_results: int = 0
    search_time: float = 0.0
    sources_used: List[str] = field(default_factory=list)
    query_processed: str = ""
    strategy_used: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'results': [result.to_dict() for result in self.results],
            'total_results': self.total_results,
            'search_time': self.search_time,
            'sources_used': self.sources_used,
            'query_processed': self.query_processed,
            'strategy_used': self.strategy_used,
            'metadata': self.metadata
        }

class SearchStrategy:
    """Determines the best search strategy for a query"""
    
    def __init__(self):
        self.medical_keywords = self._load_medical_keywords()
        self.emergency_keywords = self._load_emergency_keywords()
        
    def _load_medical_keywords(self) -> List[str]:
        """Load medical domain keywords"""
        return [
            # Symptoms
            'symptoms', 'pain', 'fever', 'headache', 'nausea', 'fatigue', 'cough',
            'rash', 'swelling', 'bleeding', 'dizziness', 'shortness of breath',
            
            # Conditions
            'diabetes', 'hypertension', 'cancer', 'heart disease', 'stroke', 'asthma',
            'arthritis', 'depression', 'anxiety', 'pneumonia', 'covid', 'flu',
            
            # Medical terms
            'diagnosis', 'treatment', 'medication', 'therapy', 'surgery', 'prognosis',
            'etiology', 'pathophysiology', 'clinical', 'medical', 'patient', 'doctor',
            
            # Body systems
            'cardiac', 'respiratory', 'neurological', 'gastrointestinal', 'renal',
            'endocrine', 'musculoskeletal', 'dermatological', 'psychiatric',
            
            # Drug names (common ones)
            'aspirin', 'ibuprofen', 'acetaminophen', 'metformin', 'lisinopril',
            'atorvastatin', 'omeprazole', 'levothyroxine', 'amlodipine'
        ]
    
    def _load_emergency_keywords(self) -> List[str]:
        """Load emergency-related keywords"""
        return [
            'emergency', 'urgent', 'severe', 'critical', 'acute', 'life threatening',
            'chest pain', 'heart attack', 'stroke', 'seizure', 'unconscious',
            'difficulty breathing', 'choking', 'overdose', 'poisoning', 'allergic reaction',
            'anaphylaxis', 'severe bleeding', 'trauma', 'accident'
        ]
    
    def determine_search_type(self, query: str, query_type: str = "general") -> SearchType:
        """Determine the best search type for a query"""
        query_lower = query.lower()
        
        # Check for emergency keywords
        if any(keyword in query_lower for keyword in self.emergency_keywords):
            return SearchType.EMERGENCY
        
        # Check for medical content
        medical_keyword_count = sum(1 for keyword in self.medical_keywords 
                                  if keyword in query_lower)
        
        if query_type in ['medical_diagnosis', 'drug_information', 'symptom_inquiry', 'treatment']:
            if medical_keyword_count >= 2:
                return SearchType.HYBRID  # Both medical DB and web
            else:
                return SearchType.MEDICAL_WEB
        elif medical_keyword_count >= 1:
            return SearchType.MEDICAL_WEB
        else:
            return SearchType.GENERAL_WEB
    
    def get_search_providers(self, search_type: SearchType) -> Dict[str, List[str]]:
        """Get appropriate search providers for search type"""
        if search_type == SearchType.EMERGENCY:
            return {
                'web': ['google', 'bing'],
                'medical_db': ['pubmed']
            }
        elif search_type == SearchType.HYBRID:
            return {
                'web': ['google', 'bing'],
                'medical_db': ['pubmed', 'clinicaltrials', 'drugbank']
            }
        elif search_type == SearchType.MEDICAL_WEB:
            return {
                'web': ['google', 'bing'],
                'medical_db': ['pubmed']
            }
        elif search_type == SearchType.MEDICAL_DATABASE:
            return {
                'web': [],
                'medical_db': ['pubmed', 'clinicaltrials', 'drugbank']
            }
        else:  # GENERAL_WEB
            return {
                'web': ['google', 'bing', 'duckduckgo'],
                'medical_db': []
            }

class ResultAggregator:
    """Aggregates and ranks results from multiple sources"""
    
    def __init__(self):
        self.domain_rankings = self._load_domain_rankings()
    
    def _load_domain_rankings(self) -> Dict[str, float]:
        """Load domain authority rankings for medical content"""
        return {
            # High authority medical sites
            'pubmed.ncbi.nlm.nih.gov': 1.0,
            'who.int': 0.95,
            'cdc.gov': 0.95,
            'nih.gov': 0.9,
            'mayoclinic.org': 0.85,
            'webmd.com': 0.8,
            'medscape.com': 0.85,
            'uptodate.com': 0.9,
            'nejm.org': 0.95,
            'bmj.com': 0.9,
            'thelancet.com': 0.95,
            'nature.com': 0.9,
            'jamanetwork.com': 0.9,
            
            # Government health sites
            'fda.gov': 0.9,
            'healthline.com': 0.75,
            'medicalnewstoday.com': 0.7,
            'drugs.com': 0.8,
            
            # Lower priority
            'wikipedia.org': 0.6,
            'reddit.com': 0.3,
            'quora.com': 0.3,
            'yahoo.com': 0.4
        }
    
    async def aggregate_results(
        self,
        web_results: List[SearchResult],
        medical_db_results: List[SearchResult],
        query: SearchQuery
    ) -> List[SearchResult]:
        """Aggregate and rank results from all sources"""
        
        all_results = []
        
        # Process web results
        for result in web_results:
            scored_result = await self._score_result(result, query, is_web=True)
            all_results.append(scored_result)
        
        # Process medical database results
        for result in medical_db_results:
            scored_result = await self._score_result(result, query, is_web=False)
            all_results.append(scored_result)
        
        # Remove duplicates
        unique_results = await self._deduplicate_results(all_results)
        
        # Sort by relevance score
        ranked_results = sorted(unique_results, key=lambda x: x.relevance_score, reverse=True)
        
        return ranked_results[:query.max_results]
    
    async def _score_result(self, result: SearchResult, query: SearchQuery, is_web: bool) -> SearchResult:
        """Score a search result based on relevance and authority"""
        score = 0.0
        
        # Base relevance score
        if is_web:
            score = result.relevance_score or 0.5
        else:
            score = 0.8  # Medical databases generally more authoritative
        
        # Domain authority bonus
        domain = result.domain or self._extract_domain(result.url)
        if domain in self.domain_rankings:
            domain_score = self.domain_rankings[domain]
            score = score * 0.7 + domain_score * 0.3
        
        # Query type matching
        if query.query_type in ['medical_diagnosis', 'drug_information']:
            if any(med_domain in domain for med_domain in 
                   ['pubmed', 'who.int', 'cdc.gov', 'mayoclinic', 'medscape']):
                score += 0.1
        
        # Recency bonus for time-sensitive queries
        if query.priority == 'emergency' and result.publication_date:
            try:
                pub_date = datetime.fromisoformat(result.publication_date.replace('Z', '+00:00'))
                days_old = (datetime.now().replace(tzinfo=pub_date.tzinfo) - pub_date).days
                if days_old < 30:  # Recent content gets bonus
                    score += 0.05
            except Exception:
                pass
        
        # Title and snippet relevance
        query_words = set(query.query.lower().split())
        title_words = set(result.title.lower().split())
        snippet_words = set(result.snippet.lower().split())
        
        title_overlap = len(query_words.intersection(title_words)) / max(len(query_words), 1)
        snippet_overlap = len(query_words.intersection(snippet_words)) / max(len(query_words), 1)
        
        score += (title_overlap * 0.1 + snippet_overlap * 0.05)
        
        # Ensure score is between 0 and 1
        result.relevance_score = max(0.0, min(1.0, score))
        return result
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL"""
        try:
            from urllib.parse import urlparse
            return urlparse(url).netloc.lower()
        except Exception:
            return ""
    
    async def _deduplicate_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Remove duplicate results based on URL and content similarity"""
        seen_urls = set()
        unique_results = []
        
        for result in results:
            # Skip exact URL duplicates
            if result.url in seen_urls:
                continue
            
            # Check for similar content
            is_duplicate = False
            for existing in unique_results:
                if self._are_similar_results(result, existing):
                    # Keep the higher scored one
                    if result.relevance_score > existing.relevance_score:
                        unique_results.remove(existing)
                        unique_results.append(result)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_results.append(result)
                seen_urls.add(result.url)
        
        return unique_results
    
    def _are_similar_results(self, result1: SearchResult, result2: SearchResult) -> bool:
        """Check if two results are similar enough to be considered duplicates"""
        # Similar titles
        title_similarity = self._text_similarity(result1.title.lower(), result2.title.lower())
        if title_similarity > 0.8:
            return True
        
        # Similar snippets
        snippet_similarity = self._text_similarity(result1.snippet.lower(), result2.snippet.lower())
        if snippet_similarity > 0.9:
            return True
        
        return False
    
    def _text_similarity(self, text1: str, text2: str) -> float:
        """Calculate simple text similarity"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0

class SearchRouter:
    """Main search router that orchestrates all search operations"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Initialize components
        self.strategy = SearchStrategy()
        self.aggregator = ResultAggregator()
        self.web_search_client = WebSearchClient()
        self.medical_api_client = MedicalAPIClient()
        
        # Performance tracking
        self.search_stats = {
            'total_searches': 0,
            'successful_searches': 0,
            'failed_searches': 0,
            'average_search_time': 0.0,
            'sources_used': {},
            'search_types': {}
        }
        
        self.logger.info("Search router initialized successfully")
    
    async def search(
        self,
        query: str,
        query_type: str = "general",
        max_results: int = 10,
        time_filter: Optional[str] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Main search method - returns list of dictionaries for compatibility"""
        search_query = SearchQuery(
            query=query,
            query_type=query_type,
            max_results=max_results,
            time_filter=time_filter,
            **kwargs
        )
        
        response = await self.search_comprehensive(search_query)
        return [result.to_dict() for result in response.results]
    
    async def search_comprehensive(self, search_query: SearchQuery) -> SearchResponse:
        """Comprehensive search with full response metadata"""
        start_time = time.time()
        
        try:
            self.logger.info(f"Processing search query: {search_query.query[:100]}...")
            
            # Determine search strategy
            search_type = self.strategy.determine_search_type(
                search_query.query, 
                search_query.query_type
            )
            search_query.search_type = search_type
            
            # Get appropriate providers
            providers = self.strategy.get_search_providers(search_type)
            
            # Execute searches in parallel
            results = await self._execute_parallel_search(search_query, providers)
            
            # Aggregate and rank results
            final_results = await self.aggregator.aggregate_results(
                results['web_results'],
                results['medical_db_results'], 
                search_query
            )
            
            # Create response
            search_time = time.time() - start_time
            response = SearchResponse(
                results=final_results,
                total_results=len(final_results),
                search_time=search_time,
                sources_used=results['sources_used'],
                query_processed=search_query.query,
                strategy_used=search_type.value,
                metadata={
                    'original_query_type': search_query.query_type,
                    'web_results_count': len(results['web_results']),
                    'medical_db_results_count': len(results['medical_db_results']),
                    'providers_attempted': providers,
                    'search_timestamp': datetime.now().isoformat()
                }
            )
            
            # Update statistics
            self._update_stats(search_type.value, True, search_time, results['sources_used'])
            
            self.logger.info(f"Search completed: {len(final_results)} results in {search_time:.2f}s")
            return response
            
        except Exception as e:
            search_time = time.time() - start_time
            self._update_stats("unknown", False, search_time, [])
            self.logger.error(f"Search failed: {e}")
            
            # Return empty response with error info
            return SearchResponse(
                results=[],
                total_results=0,
                search_time=search_time,
                query_processed=search_query.query,
                strategy_used="error",
                metadata={'error': str(e)}
            )
    
    async def _execute_parallel_search(
        self, 
        search_query: SearchQuery, 
        providers: Dict[str, List[str]]
    ) -> Dict[str, Any]:
        """Execute web and medical database searches in parallel"""
        
        web_task = None
        medical_task = None
        sources_used = []
        
        # Create search tasks
        if providers['web']:
            web_task = asyncio.create_task(
                self.web_search_client.search_multiple_providers(
                    search_query, providers['web']
                )
            )
            sources_used.extend(providers['web'])
        
        if providers['medical_db']:
            medical_task = asyncio.create_task(
                self.medical_api_client.search_multiple_databases(
                    search_query, providers['medical_db']
                )
            )
            sources_used.extend(providers['medical_db'])
        
        # Execute tasks
        web_results = []
        medical_db_results = []
        
        if web_task:
            try:
                web_results = await web_task
            except Exception as e:
                self.logger.error(f"Web search failed: {e}")
        
        if medical_task:
            try:
                medical_db_results = await medical_task
            except Exception as e:
                self.logger.error(f"Medical database search failed: {e}")
        
        return {
            'web_results': web_results,
            'medical_db_results': medical_db_results,
            'sources_used': sources_used
        }
    
    def _update_stats(self, search_type: str, success: bool, search_time: float, sources: List[str]):
        """Update search statistics"""
        self.search_stats['total_searches'] += 1
        
        if success:
            self.search_stats['successful_searches'] += 1
        else:
            self.search_stats['failed_searches'] += 1
        
        # Update average search time
        total = self.search_stats['total_searches']
        current_avg = self.search_stats['average_search_time']
        self.search_stats['average_search_time'] = (
            (current_avg * (total - 1) + search_time) / total
        )
        
        # Update search type usage
        if search_type not in self.search_stats['search_types']:
            self.search_stats['search_types'][search_type] = 0
        self.search_stats['search_types'][search_type] += 1
        
        # Update sources usage
        for source in sources:
            if source not in self.search_stats['sources_used']:
                self.search_stats['sources_used'][source] = 0
            self.search_stats['sources_used'][source] += 1
    
    async def search_medical_emergency(self, query: str) -> List[Dict[str, Any]]:
        """Specialized search for medical emergencies"""
        emergency_query = SearchQuery(
            query=query,
            search_type=SearchType.EMERGENCY,
            query_type="emergency",
            max_results=5,  # Fewer results for speed
            priority="emergency"
        )
        
        # Use fastest providers only
        providers = {
            'web': ['google'],  # Fastest web search
            'medical_db': ['pubmed']  # Most reliable medical source
        }
        
        start_time = time.time()
        results = await self._execute_parallel_search(emergency_query, providers)
        
        # Quick aggregation without extensive processing
        all_results = results['web_results'] + results['medical_db_results']
        
        # Sort by relevance and return top results
        sorted_results = sorted(all_results, key=lambda x: x.relevance_score, reverse=True)
        
        search_time = time.time() - start_time
        self.logger.warning(f"Emergency search completed in {search_time:.2f}s for: {query[:50]}")
        
        return [result.to_dict() for result in sorted_results[:5]]
    
    async def search_drug_information(self, drug_name: str, query_context: str = "") -> List[Dict[str, Any]]:
        """Specialized search for drug information"""
        full_query = f"{drug_name} {query_context}".strip()
        
        drug_query = SearchQuery(
            query=full_query,
            search_type=SearchType.HYBRID,
            query_type="drug_information",
            max_results=15,
            domain_filter=['drugs.com', 'drugbank.com', 'rxlist.com', 'medscape.com']
        )
        
        response = await self.search_comprehensive(drug_query)
        return [result.to_dict() for result in response.results]
    
    def get_search_stats(self) -> Dict[str, Any]:
        """Get search router statistics"""
        return self.search_stats.copy()
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on search components"""
        try:
            # Test web search
            web_health = await self.web_search_client.health_check()
            
            # Test medical API
            medical_health = await self.medical_api_client.health_check()
            
            # Overall health
            overall_healthy = web_health.get('status') == 'healthy' and medical_health.get('status') == 'healthy'
            
            return {
                'status': 'healthy' if overall_healthy else 'degraded',
                'web_search': web_health,
                'medical_apis': medical_health,
                'search_stats': self.search_stats,
                'total_searches': self.search_stats['total_searches'],
                'success_rate': (
                    self.search_stats['successful_searches'] / 
                    max(1, self.search_stats['total_searches'])
                ),
                'average_search_time': self.search_stats['average_search_time']
            }
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e)
            }

# Utility functions
async def create_search_router() -> SearchRouter:
    """Create and initialize search router"""
    return SearchRouter()

async def quick_search(query: str, query_type: str = "general", max_results: int = 10) -> List[Dict[str, Any]]:
    """Quick search utility function"""
    router = SearchRouter()
    return await router.search(query, query_type, max_results)

if __name__ == "__main__":
    # Test search router
    async def test_search_router():
        router = SearchRouter()
        
        # Test general search
        print("Testing general search...")
        results = await router.search(
            query="What is diabetes?",
            query_type="medical_diagnosis",
            max_results=5
        )
        
        print(f"Found {len(results)} results:")
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['title'][:80]}...")
            print(f"   Source: {result['source']}")
            print(f"   Score: {result['relevance_score']:.3f}")
            print()
        
        # Test emergency search
        print("Testing emergency search...")
        emergency_results = await router.search_medical_emergency(
            "chest pain difficulty breathing"
        )
        print(f"Emergency search found {len(emergency_results)} results")
        
        # Test drug search
        print("Testing drug information search...")
        drug_results = await router.search_drug_information(
            "metformin", "side effects interactions"
        )
        print(f"Drug search found {len(drug_results)} results")
        
        # Health check
        health = await router.health_check()
        print(f"Health status: {health['status']}")
        print(f"Search stats: {router.get_search_stats()}")
    
    # Run test
    # asyncio.run(test_search_router())
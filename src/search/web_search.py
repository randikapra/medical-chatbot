"""
Web Search Engine for Medical Chatbot
Handles Google, Bing, and DuckDuckGo search with medical optimization
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Union
import json
import hashlib
from datetime import datetime
import aiohttp
import backoff

from config import (
    settings, api_config_manager, SearchProvider,
    get_search_api_config, get_enabled_search_apis
)
from .search_router import SearchResult
from ..utils.logger import get_logger
from ..utils.exceptions import SearchError

logger = get_logger(__name__)

class WebSearchProvider:
    """Base class for web search providers"""
    
    def __init__(self, provider: SearchProvider, config):
        self.provider = provider
        self.config = config
        self.logger = get_logger(f"WebSearch.{provider.value}")
        self.session = None
        
        # Performance tracking
        self.search_count = 0
        self.error_count = 0
        self.average_response_time = 0.0
    
    async def initialize(self):
        """Initialize the search provider"""
        timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
        self.session = aiohttp.ClientSession(timeout=timeout)
    
    async def search(
        self, 
        query: str, 
        max_results: int = 10,
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Search with the provider"""
        raise NotImplementedError
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check for the provider"""
        return {
            'status': 'healthy' if self.session and not self.session.closed else 'unhealthy',
            'provider': self.provider.value,
            'search_count': self.search_count,
            'error_count': self.error_count,
            'success_rate': (self.search_count - self.error_count) / max(1, self.search_count),
            'average_response_time': self.average_response_time
        }
    
    async def close(self):
        """Close the provider"""
        if self.session and not self.session.closed:
            await self.session.close()
    
    def _update_stats(self, response_time: float, success: bool):
        """Update provider statistics"""
        self.search_count += 1
        
        if not success:
            self.error_count += 1
        
        if self.average_response_time == 0:
            self.average_response_time = response_time
        else:
            self.average_response_time = (
                0.9 * self.average_response_time + 0.1 * response_time
            )

class GoogleSearchProvider(WebSearchProvider):
    """Google Custom Search API provider"""
    
    def __init__(self, config):
        super().__init__(SearchProvider.GOOGLE, config)
        self.base_url = "https://www.googleapis.com/customsearch/v1"
    
    @backoff.on_exception(
        backoff.expo,
        (aiohttp.ClientError, asyncio.TimeoutError),
        max_tries=3,
        factor=2
    )
    async def search(
        self, 
        query: str, 
        max_results: int = 10,
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Search using Google Custom Search API"""
        start_time = time.time()
        
        try:
            # Prepare search parameters
            search_query = self._prepare_medical_query(query, context)
            
            params = {
                'key': self.config.api_key.get_secret_value(),
                'cx': self.config.custom_search_engine_id,
                'q': search_query,
                'num': min(max_results, 10),  # Google limit
                'gl': self.config.gl,
                'hl': self.config.hl,
                'lr': self.config.lr,
                'safe': 'active' if self.config.safe_search else 'off'
            }
            
            # Add date restriction for recent info
            if context and context.get('requires_recent_info'):
                params['dateRestrict'] = 'y1'  # Last year
            
            # Make request
            async with self.session.get(self.base_url, params=params) as response:
                if response.status != 200:
                    raise SearchError(f"Google Search API error: {response.status}")
                
                data = await response.json()
                results = self._parse_google_results(data, query)
                
                response_time = time.time() - start_time
                self._update_stats(response_time, True)
                
                self.logger.debug(f"Google search returned {len(results)} results in {response_time:.2f}s")
                return results
        
        except Exception as e:
            response_time = time.time() - start_time
            self._update_stats(response_time, False)
            self.logger.error(f"Google search failed: {e}")
            return []
    
    def _prepare_medical_query(self, query: str, context: Dict[str, Any] = None) -> str:
        """Prepare query with medical focus"""
        if not context or not context.get('medical_focus'):
            return query
        
        # Add medical domain preferences
        medical_terms = []
        if context.get('query_type') == 'drug_information':
            medical_terms.extend(['medication', 'drug', 'pharmaceutical'])
        elif context.get('query_type') == 'medical_diagnosis':
            medical_terms.extend(['medical', 'diagnosis', 'symptoms'])
        
        # Boost medical domains in search
        domain_boost = ' site:pubmed.ncbi.nlm.nih.gov OR site:mayoclinic.org OR site:webmd.com'
        
        if medical_terms:
            query += ' ' + ' OR '.join(medical_terms)
        
        return query
    
    def _parse_google_results(self, data: Dict[str, Any], original_query: str) -> List[SearchResult]:
        """Parse Google search results"""
        results = []
        
        items = data.get('items', [])
        for i, item in enumerate(items):
            try:
                result = SearchResult(
                    id=f"google_{hashlib.md5(item.get('link', '').encode()).hexdigest()[:8]}",
                    title=item.get('title', 'No Title'),
                    content=item.get('snippet', ''),
                    url=item.get('link'),
                    source='google',
                    source_type='web',
                    relevance_score=max(0.1, 1.0 - (i * 0.1)),  # Decreasing score
                    snippet=item.get('snippet', ''),
                    metadata={
                        'display_link': item.get('displayLink', ''),
                        'formatted_url': item.get('formattedUrl', ''),
                        'page_map': item.get('pagemap', {}),
                        'search_engine': 'google'
                    }
                )
                results.append(result)
            except Exception as e:
                self.logger.warning(f"Failed to parse Google result {i}: {e}")
                continue
        
        return results

class BingSearchProvider(WebSearchProvider):
    """Bing Search API provider"""
    
    def __init__(self, config):
        super().__init__(SearchProvider.BING, config)
        self.base_url = "https://api.bing.microsoft.com/v7.0/search"
    
    @backoff.on_exception(
        backoff.expo,
        (aiohttp.ClientError, asyncio.TimeoutError),
        max_tries=3,
        factor=2
    )
    async def search(
        self, 
        query: str, 
        max_results: int = 10,
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Search using Bing Search API"""
        start_time = time.time()
        
        try:
            # Prepare headers
            headers = {
                'Ocp-Apim-Subscription-Key': self.config.api_key.get_secret_value()
            }
            
            # Prepare search parameters
            search_query = self._prepare_medical_query(query, context)
            
            params = {
                'q': search_query,
                'count': min(max_results, 50),  # Bing limit
                'offset': 0,
                'mkt': self.config.market,
                'safesearch': 'Strict' if self.config.safe_search else 'Off',
                'responseFilter': 'webpages',
                'textDecorations': False,
                'textFormat': 'Raw'
            }
            
            # Add freshness filter for recent info
            if context and context.get('requires_recent_info'):
                params['freshness'] = 'Month'
            
            # Make request
            async with self.session.get(
                self.base_url, 
                headers=headers, 
                params=params
            ) as response:
                if response.status != 200:
                    raise SearchError(f"Bing Search API error: {response.status}")
                
                data = await response.json()
                results = self._parse_bing_results(data, query)
                
                response_time = time.time() - start_time
                self._update_stats(response_time, True)
                
                self.logger.debug(f"Bing search returned {len(results)} results in {response_time:.2f}s")
                return results
        
        except Exception as e:
            response_time = time.time() - start_time
            self._update_stats(response_time, False)
            self.logger.error(f"Bing search failed: {e}")
            return []
    
    def _prepare_medical_query(self, query: str, context: Dict[str, Any] = None) -> str:
        """Prepare query with medical focus for Bing"""
        if not context or not context.get('medical_focus'):
            return query
        
        # Add medical site preferences
        medical_sites = [
            'pubmed.ncbi.nlm.nih.gov',
            'mayoclinic.org', 
            'webmd.com',
            'medscape.com',
            'who.int',
            'cdc.gov'
        ]
        
        # Boost medical sites
        site_boost = ' (' + ' OR '.join(f'site:{site}' for site in medical_sites) + ')'
        
        return query + site_boost
    
    def _parse_bing_results(self, data: Dict[str, Any], original_query: str) -> List[SearchResult]:
        """Parse Bing search results"""
        results = []
        
        web_pages = data.get('webPages', {})
        items = web_pages.get('value', [])
        
        for i, item in enumerate(items):
            try:
                result = SearchResult(
                    id=f"bing_{hashlib.md5(item.get('url', '').encode()).hexdigest()[:8]}",
                    title=item.get('name', 'No Title'),
                    content=item.get('snippet', ''),
                    url=item.get('url'),
                    source='bing',
                    source_type='web',
                    relevance_score=max(0.1, 1.0 - (i * 0.08)),  # Decreasing score
                    snippet=item.get('snippet', ''),
                    publication_date=item.get('dateLastCrawled'),
                    metadata={
                        'display_url': item.get('displayUrl', ''),
                        'deep_links': item.get('deepLinks', []),
                        'search_engine': 'bing'
                    }
                )
                results.append(result)
            except Exception as e:
                self.logger.warning(f"Failed to parse Bing result {i}: {e}")
                continue
        
        return results

class DuckDuckGoProvider(WebSearchProvider):
    """DuckDuckGo search provider"""
    
    def __init__(self, config):
        super().__init__(SearchProvider.DUCKDUCKGO, config)
        self.base_url = "https://api.duckduckgo.com"
    
    async def search(
        self, 
        query: str, 
        max_results: int = 10,
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Search using DuckDuckGo API"""
        start_time = time.time()
        
        try:
            # DuckDuckGo has limited API, this is a simplified implementation
            # In production, you might use their instant answer API or scraping
            
            search_query = self._prepare_medical_query(query, context)
            
            params = {
                'q': search_query,
                'format': 'json',
                'no_redirect': '1',
                'no_html': '1',
                'skip_disambig': '1'
            }
            
            async with self.session.get(self.base_url, params=params) as response:
                if response.status != 200:
                    raise SearchError(f"DuckDuckGo API error: {response.status}")
                
                data = await response.json()
                results = self._parse_duckduckgo_results(data, query)
                
                response_time = time.time() - start_time
                self._update_stats(response_time, True)
                
                self.logger.debug(f"DuckDuckGo search returned {len(results)} results in {response_time:.2f}s")
                return results
        
        except Exception as e:
            response_time = time.time() - start_time
            self._update_stats(response_time, False)
            self.logger.error(f"DuckDuckGo search failed: {e}")
            return []
    
    def _prepare_medical_query(self, query: str, context: Dict[str, Any] = None) -> str:
        """Prepare medical query for DuckDuckGo"""
        if not context or not context.get('medical_focus'):
            return query
        
        # Add medical context
        medical_suffix = ' medical health'
        return query + medical_suffix
    
    def _parse_duckduckgo_results(self, data: Dict[str, Any], original_query: str) -> List[SearchResult]:
        """Parse DuckDuckGo results"""
        results = []
        
        # DuckDuckGo instant answers
        if data.get('Answer'):
            result = SearchResult(
                id=f"ddg_answer_{hashlib.md5(original_query.encode()).hexdigest()[:8]}",
                title="DuckDuckGo Instant Answer",
                content=data['Answer'],
                url=data.get('AbstractURL'),
                source='duckduckgo',
                source_type='web',
                relevance_score=0.9,
                snippet=data.get('Answer', ''),
                metadata={
                    'answer_type': data.get('AnswerType', ''),
                    'search_engine': 'duckduckgo'
                }
            )
            results.append(result)
        
        # Related topics
        for i, topic in enumerate(data.get('RelatedTopics', [])[:5]):
            if isinstance(topic, dict) and topic.get('Text'):
                result = SearchResult(
                    id=f"ddg_topic_{i}_{hashlib.md5(topic['Text'].encode()).hexdigest()[:8]}",
                    title=topic.get('Text', '').split(' - ')[0],
                    content=topic.get('Text', ''),
                    url=topic.get('FirstURL'),
                    source='duckduckgo',
                    source_type='web',
                    relevance_score=max(0.2, 0.8 - (i * 0.1)),
                    snippet=topic.get('Text', ''),
                    metadata={
                        'topic_type': 'related',
                        'search_engine': 'duckduckgo'
                    }
                )
                results.append(result)
        
        return results

class WebSearchEngine:
    """Main web search engine coordinator"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.providers: Dict[SearchProvider, WebSearchProvider] = {}
        self.initialized = False
        
        # Search caching
        self.search_cache = {}
        self.cache_ttl = 3600  # 1 hour
        self.max_cache_size = 1000
    
    async def initialize(self):
        """Initialize all available search providers"""
        try:
            if self.initialized:
                return
            
            self.logger.info("Initializing web search engine...")
            
            # Get enabled search APIs
            enabled_apis = get_enabled_search_apis()
            
            for provider, config in enabled_apis.items():
                try:
                    # Create provider instance
                    if provider == SearchProvider.GOOGLE:
                        search_provider = GoogleSearchProvider(config)
                    elif provider == SearchProvider.BING:
                        search_provider = BingSearchProvider(config)
                    elif provider == SearchProvider.DUCKDUCKGO:
                        search_provider = DuckDuckGoProvider(config)
                    else:
                        self.logger.warning(f"Unknown search provider: {provider}")
                        continue
                    
                    # Initialize provider
                    await search_provider.initialize()
                    self.providers[provider] = search_provider
                    
                    self.logger.info(f"Initialized {provider.value} search provider")
                    
                except Exception as e:
                    self.logger.error(f"Failed to initialize {provider.value}: {e}")
                    continue
            
            if not self.providers:
                raise SearchError("No search providers available")
            
            self.initialized = True
            self.logger.info(f"Web search engine initialized with {len(self.providers)} providers")
            
        except Exception as e:
            self.logger.error(f"Web search engine initialization failed: {e}")
            raise SearchError(f"Web search initialization failed: {e}")
    
    async def search(
        self,
        query: str,
        max_results: int = 10,
        context: Dict[str, Any] = None,
        preferred_provider: Optional[SearchProvider] = None
    ) -> List[SearchResult]:
        """Search using available providers"""
        try:
            if not self.initialized:
                await self.initialize()
            
            # Check cache first
            cache_key = self._generate_cache_key(query, max_results, context)
            cached_results = self._get_from_cache(cache_key)
            if cached_results:
                self.logger.debug(f"Returning cached results for query: {query[:50]}...")
                return cached_results
            
            # Determine provider to use
            provider = await self._select_provider(preferred_provider, context)
            if not provider:
                self.logger.error("No available search provider")
                return []
            
            # Execute search
            results = await self.providers[provider].search(
                query=query,
                max_results=max_results,
                context=context
            )
            
            # Cache results
            self._add_to_cache(cache_key, results)
            
            # Filter and enhance results
            filtered_results = await self._filter_results(results, context)
            
            self.logger.info(f"Web search returned {len(filtered_results)} results using {provider.value}")
            return filtered_results
            
        except Exception as e:
            self.logger.error(f"Web search failed: {e}")
            return []
    
    async def _select_provider(
        self, 
        preferred: Optional[SearchProvider], 
        context: Dict[str, Any] = None
    ) -> Optional[SearchProvider]:
        """Select best available provider"""
        if preferred and preferred in self.providers:
            return preferred
        
        # Priority order based on medical focus
        if context and context.get('medical_focus'):
            priority_order = [SearchProvider.GOOGLE, SearchProvider.BING, SearchProvider.DUCKDUCKGO]
        else:
            priority_order = [SearchProvider.BING, SearchProvider.GOOGLE, SearchProvider.DUCKDUCKGO]
        
        for provider in priority_order:
            if provider in self.providers:
                return provider
        
        # Return any available provider
        return next(iter(self.providers.keys())) if self.providers else None
    
    async def _filter_results(
        self, 
        results: List[SearchResult], 
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Filter and enhance search results"""
        if not results:
            return results
        
        filtered_results = []
        
        for result in results:
            # Skip if no content
            if not result.content.strip():
                continue
            
            # Skip obvious spam/low quality
            if self._is_low_quality_result(result):
                continue
            
            # Enhance medical results
            if context and context.get('medical_focus'):
                result = await self._enhance_medical_result(result, context)
            
            filtered_results.append(result)
        
        return filtered_results
    
    def _is_low_quality_result(self, result: SearchResult) -> bool:
        """Check if result is low quality"""
        # Very short content
        if len(result.content) < 50:
            return True
        
        # Spam indicators
        spam_indicators = ['click here', 'buy now', 'limited time', 'free trial']
        content_lower = result.content.lower()
        
        if sum(1 for indicator in spam_indicators if indicator in content_lower) >= 2:
            return True
        
        return False
    
    async def _enhance_medical_result(
        self, 
        result: SearchResult, 
        context: Dict[str, Any]
    ) -> SearchResult:
        """Enhance medical search results"""
        # Extract medical information
        content_lower = result.content.lower()
        
        # Detect medical specialties
        specialties = {
            'cardiology': ['heart', 'cardiac', 'cardiovascular'],
            'endocrinology': ['diabetes', 'hormone', 'endocrine'],
            'neurology': ['brain', 'neurological', 'nervous'],
            'oncology': ['cancer', 'tumor', 'oncology'],
            'pulmonology': ['lung', 'respiratory', 'breathing']
        }
        
        detected_specialties = []
        for specialty, keywords in specialties.items():
            if any(keyword in content_lower for keyword in keywords):
                detected_specialties.append(specialty)
        
        if detected_specialties:
            result.metadata['medical_specialties'] = detected_specialties
        
        # Boost medical authority sites
        medical_domains = [
            'pubmed.ncbi.nlm.nih.gov', 'who.int', 'cdc.gov', 'fda.gov',
            'mayoclinic.org', 'webmd.com', 'medscape.com', 'nejm.org',
            'bmj.com', 'thelancet.com', 'jamanetwork.com'
        ]
        
        if result.url:
            for domain in medical_domains:
                if domain in result.url.lower():
                    result.relevance_score = min(1.0, result.relevance_score * 1.2)
                    result.metadata['medical_authority'] = True
                    break
        
        return result
    
    def _generate_cache_key(
        self, 
        query: str, 
        max_results: int, 
        context: Dict[str, Any] = None
    ) -> str:
        """Generate cache key for search query"""
        cache_data = {
            'query': query.lower().strip(),
            'max_results': max_results,
            'medical_focus': context.get('medical_focus', False) if context else False,
            'query_type': context.get('query_type', 'general') if context else 'general'
        }
        
        cache_string = json.dumps(cache_data, sort_keys=True)
        return hashlib.md5(cache_string.encode()).hexdigest()
    
    def _get_from_cache(self, cache_key: str) -> Optional[List[SearchResult]]:
        """Get results from cache"""
        if cache_key in self.search_cache:
            cached_data = self.search_cache[cache_key]
            
            # Check if cache is still valid
            if time.time() - cached_data['timestamp'] < self.cache_ttl:
                return cached_data['results']
            else:
                del self.search_cache[cache_key]
        
        return None
    
    def _add_to_cache(self, cache_key: str, results: List[SearchResult]):
        """Add results to cache"""
        # Clean cache if too large
        if len(self.search_cache) >= self.max_cache_size:
            self._cleanup_cache()
        
        self.search_cache[cache_key] = {
            'results': results,
            'timestamp': time.time()
        }
    
    def _cleanup_cache(self):
        """Remove oldest cache entries"""
        if not self.search_cache:
            return
        
        # Remove oldest 25% of entries
        sorted_entries = sorted(
            self.search_cache.items(),
            key=lambda x: x[1]['timestamp']
        )
        
        entries_to_remove = len(sorted_entries) // 4
        for i in range(entries_to_remove):
            del self.search_cache[sorted_entries[i][0]]
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check for web search engine"""
        try:
            health_status = {
                'status': 'healthy',
                'initialized': self.initialized,
                'providers': {},
                'cache_size': len(self.search_cache)
            }
            
            # Check each provider
            failed_providers = []
            for provider, search_provider in self.providers.items():
                try:
                    provider_health = await search_provider.health_check()
                    health_status['providers'][provider.value] = provider_health['status']
                    
                    if provider_health['status'] != 'healthy':
                        failed_providers.append(provider.value)
                except Exception as e:
                    health_status['providers'][provider.value] = 'error'
                    failed_providers.append(provider.value)
            
            if failed_providers:
                health_status['status'] = 'degraded'
                health_status['failed_providers'] = failed_providers
            
            return health_status
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'initialized': self.initialized
            }
    
    async def close(self):
        """Close web search engine"""
        try:
            for provider in self.providers.values():
                await provider.close()
            
            self.providers.clear()
            self.search_cache.clear()
            self.initialized = False
            
            self.logger.info("Web search engine closed successfully")
            
        except Exception as e:
            self.logger.error(f"Error closing web search engine: {e}")

if __name__ == "__main__":
    # Test web search engine
    async def test_web_search():
        print("Testing Web Search Engine...")
        
        try:
            engine = WebSearchEngine()
            await engine.initialize()
            print("✓ Engine initialized")
            
            # Test health check
            health = await engine.health_check()
            print(f"✓ Health status: {health['status']}")
            print(f"  Available providers: {list(health['providers'].keys())}")
            
            # Test medical search
            results = await engine.search(
                query="diabetes treatment guidelines",
                max_results=5,
                context={
                    'medical_focus': True,
                    'query_type': 'medical_diagnosis'
                }
            )
            
            print(f"✓ Medical search: {len(results)} results")
            for i, result in enumerate(results[:3], 1):
                print(f"   {i}. {result.title[:60]}...")
                print(f"      URL: {result.url}")
                print(f"      Score: {result.relevance_score:.3f}")
            
            await engine.close()
            print("✓ Engine closed successfully")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run test
    # asyncio.run(test_web_search())
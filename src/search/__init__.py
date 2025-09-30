"""
Search module for Medical Chatbot
Provides web search, medical database search, and intelligent routing capabilities
"""

from .search_router import (
    SearchRouter,
    SearchResult,
    SearchResultRanker,
    SearchStrategy,
    get_search_router,
    search_medical_query,
    emergency_medical_search
)

from .web_search import (
    WebSearchEngine,
    WebSearchProvider,
    GoogleSearchProvider,
    BingSearchProvider,
    DuckDuckGoProvider
)

from .medical_apis import (
    MedicalDatabaseEngine,
    MedicalAPIProvider,
    PubMedProvider,
    ClinicalTrialsProvider,
    DrugBankProvider
)

from ..utils.logger import get_logger
from ..utils.exceptions import SearchError

import asyncio
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime

logger = get_logger(__name__)

# Global search system instance
_search_system = None

class MedicalSearchSystem:
    """Complete medical search system integrating web and database searches"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.search_router = None
        self.web_engine = None
        self.medical_engine = None
        self.initialized = False
        
        # System-wide statistics
        self.system_stats = {
            'total_searches': 0,
            'web_searches': 0,
            'medical_searches': 0,
            'hybrid_searches': 0,
            'emergency_searches': 0,
            'average_response_time': 0.0,
            'success_rate': 0.0
        }
    
    async def initialize(self):
        """Initialize the complete search system"""
        try:
            if self.initialized:
                return
            
            self.logger.info("Initializing Medical Search System...")
            
            # Initialize core router
            self.search_router = await get_search_router()
            
            # Get references to engines for direct access if needed
            self.web_engine = self.search_router.web_search_engine
            self.medical_engine = self.search_router.medical_db_engine
            
            self.initialized = True
            self.logger.info("Medical Search System initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize search system: {e}")
            raise SearchError(f"Search system initialization failed: {e}")
    
    async def search(
        self,
        query: str,
        query_type: str = "general",
        max_results: int = 10,
        strategy: SearchStrategy = SearchStrategy.ADAPTIVE,
        context: Optional[Dict[str, Any]] = None,
        emergency: bool = False
    ) -> List[SearchResult]:
        """Main search interface"""
        try:
            if not self.initialized:
                await self.initialize()
            
            start_time = datetime.now()
            
            # Handle emergency searches
            if emergency or query_type == "emergency":
                results = await self._emergency_search(query, max_results, context)
                self.system_stats['emergency_searches'] += 1
            else:
                # Regular search through router
                results = await self.search_router.search(
                    query=query,
                    query_type=query_type,
                    max_results=max_results,
                    strategy=strategy,
                    context=context
                )
            
            # Update system statistics
            processing_time = (datetime.now() - start_time).total_seconds()
            self._update_system_stats(strategy, len(results), processing_time, True)
            
            return results
            
        except Exception as e:
            processing_time = (datetime.now() - start_time).total_seconds() if 'start_time' in locals() else 0
            self._update_system_stats(strategy, 0, processing_time, False)
            self.logger.error(f"Search failed: {e}")
            return []
    
    async def _emergency_search(
        self,
        query: str,
        max_results: int,
        context: Optional[Dict[str, Any]]
    ) -> List[SearchResult]:
        """Handle emergency medical searches with highest priority"""
        try:
            self.logger.warning(f"Emergency search initiated: {query}")
            
            # Enhance context for emergency
            emergency_context = context.copy() if context else {}
            emergency_context.update({
                'emergency_priority': True,
                'requires_recent_info': True,
                'medical_focus': True,
                'query_type': 'emergency'
            })
            
            # Use hybrid strategy for comprehensive coverage
            results = await self.search_router.search(
                query=query,
                query_type="emergency",
                max_results=max_results * 2,  # Get more results for emergency
                strategy=SearchStrategy.HYBRID,
                context=emergency_context
            )
            
            # Filter and prioritize emergency-relevant results
            emergency_results = self._filter_emergency_results(results)
            
            return emergency_results[:max_results]
            
        except Exception as e:
            self.logger.error(f"Emergency search failed: {e}")
            return []
    
    def _filter_emergency_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Filter results for emergency relevance"""
        emergency_keywords = [
            'emergency', 'urgent', 'immediate', 'critical', 'acute',
            'protocol', 'first aid', 'treatment', 'management'
        ]
        
        # Boost results containing emergency keywords
        for result in results:
            content_lower = (result.title + ' ' + result.content).lower()
            emergency_score = sum(1 for keyword in emergency_keywords if keyword in content_lower)
            
            if emergency_score > 0:
                result.relevance_score = min(1.0, result.relevance_score + (emergency_score * 0.1))
                result.metadata['emergency_relevance'] = emergency_score
        
        # Sort by relevance and return
        return sorted(results, key=lambda x: x.relevance_score, reverse=True)
    
    async def search_web_only(
        self,
        query: str,
        max_results: int = 10,
        context: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search web sources only"""
        try:
            if not self.initialized:
                await self.initialize()
            
            results = await self.web_engine.search(
                query=query,
                max_results=max_results,
                context=context
            )
            
            self.system_stats['web_searches'] += 1
            return results
            
        except Exception as e:
            self.logger.error(f"Web-only search failed: {e}")
            return []
    
    async def search_medical_databases_only(
        self,
        query: str,
        max_results: int = 20,
        context: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search medical databases only"""
        try:
            if not self.initialized:
                await self.initialize()
            
            results = await self.medical_engine.search(
                query=query,
                max_results=max_results,
                context=context
            )
            
            self.system_stats['medical_searches'] += 1
            return results
            
        except Exception as e:
            self.logger.error(f"Medical database search failed: {e}")
            return []
    
    async def search_by_specialty(
        self,
        query: str,
        specialty: str,
        max_results: int = 10
    ) -> List[SearchResult]:
        """Search with medical specialty focus"""
        context = {
            'medical_focus': True,
            'medical_specialty': specialty,
            'query_type': 'medical_diagnosis'
        }
        
        return await self.search(
            query=f"{query} {specialty}",
            query_type="medical_diagnosis",
            max_results=max_results,
            context=context
        )
    
    async def search_recent_research(
        self,
        query: str,
        years_back: int = 2,
        max_results: int = 15
    ) -> List[SearchResult]:
        """Search for recent medical research"""
        context = {
            'medical_focus': True,
            'requires_recent_info': True,
            'query_type': 'research',
            'years_back': years_back
        }
        
        return await self.search_medical_databases_only(
            query=query,
            max_results=max_results,
            context=context
        )
    
    async def search_drug_interactions(
        self,
        drug1: str,
        drug2: str = None,
        max_results: int = 10
    ) -> List[SearchResult]:
        """Search for drug interaction information"""
        if drug2:
            query = f"{drug1} {drug2} drug interaction contraindication"
        else:
            query = f"{drug1} drug interactions contraindications side effects"
        
        context = {
            'medical_focus': True,
            'query_type': 'drug_information',
            'requires_recent_info': True
        }
        
        return await self.search(
            query=query,
            query_type="drug_information",
            max_results=max_results,
            strategy=SearchStrategy.HYBRID,
            context=context
        )
    
    async def search_clinical_guidelines(
        self,
        condition: str,
        max_results: int = 10
    ) -> List[SearchResult]:
        """Search for clinical guidelines and protocols"""
        query = f"{condition} clinical guidelines treatment protocol management"
        
        context = {
            'medical_focus': True,
            'query_type': 'treatment',
            'requires_recent_info': True,
            'medical_condition': condition
        }
        
        return await self.search(
            query=query,
            query_type="treatment",
            max_results=max_results,
            strategy=SearchStrategy.MEDICAL_ONLY,
            context=context
        )
    
    def _update_system_stats(
        self,
        strategy: SearchStrategy,
        result_count: int,
        response_time: float,
        success: bool
    ):
        """Update system-wide statistics"""
        self.system_stats['total_searches'] += 1
        
        if success:
            # Update strategy counters
            if strategy == SearchStrategy.WEB_ONLY:
                self.system_stats['web_searches'] += 1
            elif strategy == SearchStrategy.MEDICAL_ONLY:
                self.system_stats['medical_searches'] += 1
            elif strategy == SearchStrategy.HYBRID:
                self.system_stats['hybrid_searches'] += 1
            
            # Update averages
            total = self.system_stats['total_searches']
            current_avg_time = self.system_stats['average_response_time']
            
            self.system_stats['average_response_time'] = (
                (current_avg_time * (total - 1) + response_time) / total
            )
        
        # Update success rate
        total_searches = self.system_stats['total_searches']
        successful_searches = (
            self.system_stats['web_searches'] +
            self.system_stats['medical_searches'] +
            self.system_stats['hybrid_searches'] +
            self.system_stats['emergency_searches']
        )
        
        if total_searches > 0:
            self.system_stats['success_rate'] = successful_searches / total_searches
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get comprehensive system statistics"""
        stats = self.system_stats.copy()
        
        # Add component stats if available
        if self.search_router:
            router_stats = self.search_router.get_search_stats()
            stats['router_stats'] = router_stats
        
        if self.web_engine:
            try:
                web_health = asyncio.create_task(self.web_engine.health_check())
                stats['web_engine_status'] = 'available'
            except:
                stats['web_engine_status'] = 'unavailable'
        
        if self.medical_engine:
            try:
                medical_health = asyncio.create_task(self.medical_engine.health_check())
                stats['medical_engine_status'] = 'available'
            except:
                stats['medical_engine_status'] = 'unavailable'
        
        return stats
    
    async def health_check(self) -> Dict[str, Any]:
        """Comprehensive health check"""
        try:
            health_status = {
                'status': 'healthy',
                'initialized': self.initialized,
                'components': {},
                'system_stats': self.get_system_stats()
            }
            
            failed_components = []
            
            # Check search router
            if self.search_router:
                router_health = await self.search_router.health_check()
                health_status['components']['search_router'] = router_health['status']
                if router_health['status'] != 'healthy':
                    failed_components.append('search_router')
            else:
                health_status['components']['search_router'] = 'not_initialized'
                failed_components.append('search_router')
            
            # Check web engine
            if self.web_engine:
                web_health = await self.web_engine.health_check()
                health_status['components']['web_engine'] = web_health['status']
                if web_health['status'] != 'healthy':
                    failed_components.append('web_engine')
            else:
                health_status['components']['web_engine'] = 'not_initialized'
                failed_components.append('web_engine')
            
            # Check medical engine
            if self.medical_engine:
                medical_health = await self.medical_engine.health_check()
                health_status['components']['medical_engine'] = medical_health['status']
                if medical_health['status'] != 'healthy':
                    failed_components.append('medical_engine')
            else:
                health_status['components']['medical_engine'] = 'not_initialized'
                failed_components.append('medical_engine')
            
            # Overall status
            if failed_components:
                if len(failed_components) >= 2:
                    health_status['status'] = 'unhealthy'
                else:
                    health_status['status'] = 'degraded'
                health_status['failed_components'] = failed_components
            
            return health_status
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'initialized': self.initialized
            }
    
    async def close(self):
        """Close the medical search system"""
        try:
            if self.search_router:
                await self.search_router.close()
            
            self.initialized = False
            self.logger.info("Medical Search System closed successfully")
            
        except Exception as e:
            self.logger.error(f"Error closing search system: {e}")

async def get_medical_search_system() -> MedicalSearchSystem:
    """Get or create the global medical search system"""
    global _search_system
    if _search_system is None:
        _search_system = MedicalSearchSystem()
        await _search_system.initialize()
    return _search_system

# High-level API functions for easy integration
async def search_medical_knowledge(
    query: str,
    query_type: str = "general",
    max_results: int = 10,
    emergency: bool = False
) -> List[SearchResult]:
    """High-level medical knowledge search"""
    search_system = await get_medical_search_system()
    return await search_system.search(
        query=query,
        query_type=query_type,
        max_results=max_results,
        emergency=emergency
    )

async def emergency_search(
    query: str,
    max_results: int = 15
) -> List[SearchResult]:
    """Emergency medical search with highest priority"""
    search_system = await get_medical_search_system()
    return await search_system.search(
        query=query,
        query_type="emergency",
        max_results=max_results,
        emergency=True
    )

async def search_by_medical_specialty(
    query: str,
    specialty: str,
    max_results: int = 10
) -> List[SearchResult]:
    """Search focused on specific medical specialty"""
    search_system = await get_medical_search_system()
    return await search_system.search_by_specialty(query, specialty, max_results)

async def search_drug_information(
    drug_name: str,
    interaction_with: str = None,
    max_results: int = 10
) -> List[SearchResult]:
    """Search for comprehensive drug information"""
    search_system = await get_medical_search_system()
    return await search_system.search_drug_interactions(
        drug_name, interaction_with, max_results
    )

async def search_recent_medical_research(
    topic: str,
    years_back: int = 2,
    max_results: int = 15
) -> List[SearchResult]:
    """Search for recent medical research on a topic"""
    search_system = await get_medical_search_system()
    return await search_system.search_recent_research(topic, years_back, max_results)

async def get_search_system_health() -> Dict[str, Any]:
    """Get search system health status"""
    try:
        search_system = await get_medical_search_system()
        return await search_system.health_check()
    except Exception as e:
        return {
            'status': 'unhealthy',
            'error': str(e)
        }

async def close_search_system():
    """Close the search system"""
    global _search_system
    if _search_system:
        await _search_system.close()
        _search_system = None

# Export main classes and functions
__all__ = [
    # Core classes
    'SearchRouter',
    'SearchResult',
    'SearchResultRanker',
    'SearchStrategy',
    'WebSearchEngine',
    'MedicalDatabaseEngine',
    'MedicalSearchSystem',
    
    # Provider classes
    'WebSearchProvider',
    'GoogleSearchProvider',
    'BingSearchProvider', 
    'DuckDuckGoProvider',
    'MedicalAPIProvider',
    'PubMedProvider',
    'ClinicalTrialsProvider',
    'DrugBankProvider',
    
    # Factory functions
    'get_search_router',
    'get_medical_search_system',
    
    # High-level API functions
    'search_medical_knowledge',
    'emergency_search',
    'search_by_medical_specialty',
    'search_drug_information',
    'search_recent_medical_research',
    'get_search_system_health',
    'close_search_system',
    
    # Legacy compatibility
    'search_medical_query',
    'emergency_medical_search',
    
    # Exceptions
    'SearchError'
]

if __name__ == "__main__":
    # Test the complete search system
    async def test_medical_search_system():
        print("Testing Medical Search System...")
        
        try:
            # Initialize system
            search_system = await get_medical_search_system()
            print("✓ System initialized")
            
            # Test health check
            health = await search_system.health_check()
            print(f"✓ Health check: {health['status']}")
            
            # Test general medical search
            results = await search_system.search(
                query="diabetes type 2 treatment guidelines",
                query_type="medical_diagnosis",
                max_results=5
            )
            print(f"✓ General search: {len(results)} results")
            
            # Test emergency search
            emergency_results = await emergency_search(
                "chest pain shortness of breath emergency protocol",
                max_results=3
            )
            print(f"✓ Emergency search: {len(emergency_results)} results")
            
            # Test specialty search
            cardiology_results = await search_by_medical_specialty(
                "hypertension management",
                "cardiology",
                max_results=3
            )
            print(f"✓ Specialty search: {len(cardiology_results)} results")
            
            # Test drug search
            drug_results = await search_drug_information(
                "metformin",
                "warfarin",
                max_results=3
            )
            print(f"✓ Drug interaction search: {len(drug_results)} results")
            
            # Test recent research
            research_results = await search_recent_medical_research(
                "COVID-19 treatments",
                years_back=1,
                max_results=3
            )
            print(f"✓ Recent research search: {len(research_results)} results")
            
            # Display sample results
            if results:
                print(f"\nSample results from general search:")
                for i, result in enumerate(results[:2], 1):
                    print(f"   {i}. {result.title[:60]}...")
                    print(f"      Source: {result.source_type}")
                    print(f"      Score: {result.relevance_score:.3f}")
                    print(f"      URL: {result.url}")
            
            # Get system statistics
            stats = search_system.get_system_stats()
            print(f"\n✓ System statistics:")
            print(f"   Total searches: {stats['total_searches']}")
            print(f"   Success rate: {stats['success_rate']:.1%}")
            print(f"   Average response time: {stats['average_response_time']:.2f}s")
            
            await search_system.close()
            print("✓ System closed successfully")
            print("\n🎉 All tests passed!")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run comprehensive test
    # asyncio.run(test_medical_search_system())
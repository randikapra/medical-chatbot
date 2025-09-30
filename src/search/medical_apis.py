"""
Medical Database APIs for Medical Chatbot
Handles PubMed, ClinicalTrials, DrugBank, and other medical database searches
"""

import asyncio
import logging
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Any, Union
import json
import hashlib
from datetime import datetime
import aiohttp
import backoff

from config import (
    settings, api_config_manager, MedicalDatabase,
    get_medical_api_config, get_enabled_medical_apis
)
from .search_router import SearchResult
from ..utils.logger import get_logger
from ..utils.exceptions import SearchError

logger = get_logger(__name__)

class MedicalAPIProvider:
    """Base class for medical API providers"""
    
    def __init__(self, database: MedicalDatabase, config):
        self.database = database
        self.config = config
        self.logger = get_logger(f"MedicalAPI.{database.value}")
        self.session = None
        
        # Performance tracking
        self.search_count = 0
        self.error_count = 0
        self.average_response_time = 0.0
    
    async def initialize(self):
        """Initialize the API provider"""
        timeout = aiohttp.ClientTimeout(total=self.config.timeout)
        self.session = aiohttp.ClientSession(timeout=timeout)
    
    async def search(
        self, 
        query: str, 
        max_results: int = 20,
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Search the medical database"""
        raise NotImplementedError
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check for the provider"""
        return {
            'status': 'healthy' if self.session and not self.session.closed else 'unhealthy',
            'database': self.database.value,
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

class PubMedProvider(MedicalAPIProvider):
    """PubMed/NCBI Entrez API provider"""
    
    def __init__(self, config):
        super().__init__(MedicalDatabase.PUBMED, config)
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    
    @backoff.on_exception(
        backoff.expo,
        (aiohttp.ClientError, asyncio.TimeoutError),
        max_tries=3,
        factor=2
    )
    async def search(
        self, 
        query: str, 
        max_results: int = 20,
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Search PubMed using Entrez API"""
        start_time = time.time()
        
        try:
            # Step 1: Search for PMIDs
            search_query = self._prepare_pubmed_query(query, context)
            pmids = await self._search_pmids(search_query, max_results)
            
            if not pmids:
                self.logger.info("No PMIDs found for query")
                return []
            
            # Step 2: Fetch article details
            articles = await self._fetch_article_details(pmids)
            
            # Step 3: Convert to SearchResult objects
            results = self._convert_to_search_results(articles)
            
            response_time = time.time() - start_time
            self._update_stats(response_time, True)
            
            self.logger.debug(f"PubMed search returned {len(results)} results in {response_time:.2f}s")
            return results
        
        except Exception as e:
            response_time = time.time() - start_time
            self._update_stats(response_time, False)
            self.logger.error(f"PubMed search failed: {e}")
            return []
    
    def _prepare_pubmed_query(self, query: str, context: Dict[str, Any] = None) -> str:
        """Prepare query with PubMed field tags"""
        enhanced_query = query
        
        if context:
            query_type = context.get('query_type', '')
            
            # Add field restrictions based on query type
            if query_type == 'drug_information':
                enhanced_query += ' AND (pharmacology[MeSH Terms] OR drug therapy[MeSH Terms])'
            elif query_type == 'medical_diagnosis':
                enhanced_query += ' AND (diagnosis[MeSH Terms] OR pathology[MeSH Terms])'
            elif query_type == 'treatment':
                enhanced_query += ' AND (therapy[MeSH Terms] OR treatment outcome[MeSH Terms])'
            
            # Add time restrictions for recent info
            if context.get('requires_recent_info'):
                enhanced_query += ' AND ("2020/01/01"[PDAT] : "3000/12/31"[PDAT])'
        
        # Add human studies filter
        enhanced_query += ' AND "humans"[MeSH Terms]'
        
        # Add English language filter
        enhanced_query += ' AND "english"[LA]'
        
        return enhanced_query
    
    async def _search_pmids(self, query: str, max_results: int) -> List[str]:
        """Search for PMIDs using ESearch"""
        try:
            search_url = f"{self.base_url}/esearch.fcgi"
            
            params = {
                'db': 'pubmed',
                'term': query,
                'retmax': max_results,
                'retmode': 'json',
                'sort': 'relevance',
                'email': self.config.email,
                'tool': self.config.tool
            }
            
            if hasattr(self.config, 'api_key') and self.config.api_key:
                params['api_key'] = self.config.api_key
            
            async with self.session.get(search_url, params=params) as response:
                if response.status != 200:
                    raise SearchError(f"PubMed ESearch error: {response.status}")
                
                data = await response.json()
                esearch_result = data.get('esearchresult', {})
                data = await response.json()
                esearch_result = data.get('esearchresult', {})
                pmids = esearch_result.get('idlist', [])
                
                self.logger.debug(f"Found {len(pmids)} PMIDs for query")
                return pmids
        
        except Exception as e:
            self.logger.error(f"PMID search failed: {e}")
            return []
    
    async def _fetch_article_details(self, pmids: List[str]) -> List[Dict[str, Any]]:
        """Fetch article details using EFetch"""
        try:
            if not pmids:
                return []
            
            fetch_url = f"{self.base_url}/efetch.fcgi"
            
            # Process PMIDs in batches to avoid URL length limits
            batch_size = 50
            all_articles = []
            
            for i in range(0, len(pmids), batch_size):
                batch_pmids = pmids[i:i + batch_size]
                pmid_string = ','.join(batch_pmids)
                
                params = {
                    'db': 'pubmed',
                    'id': pmid_string,
                    'rettype': 'abstract',
                    'retmode': 'xml',
                    'email': self.config.email,
                    'tool': self.config.tool
                }
                
                async with self.session.get(fetch_url, params=params) as response:
                    if response.status != 200:
                        self.logger.warning(f"EFetch batch {i//batch_size + 1} failed: {response.status}")
                        continue
                    
                    xml_content = await response.text()
                    articles = self._parse_pubmed_xml(xml_content)
                    all_articles.extend(articles)
                
                # Rate limiting - NCBI allows 3 requests per second
                await asyncio.sleep(0.34)
            
            return all_articles
        
        except Exception as e:
            self.logger.error(f"Article details fetch failed: {e}")
            return []
    
    def _parse_pubmed_xml(self, xml_content: str) -> List[Dict[str, Any]]:
        """Parse PubMed XML response"""
        articles = []
        
        try:
            root = ET.fromstring(xml_content)
            
            for article_elem in root.findall('.//PubmedArticle'):
                try:
                    article = self._extract_article_info(article_elem)
                    if article:
                        articles.append(article)
                except Exception as e:
                    self.logger.warning(f"Failed to parse article: {e}")
                    continue
            
        except ET.ParseError as e:
            self.logger.error(f"XML parsing failed: {e}")
        
        return articles
    
    def _extract_article_info(self, article_elem) -> Optional[Dict[str, Any]]:
        """Extract article information from XML element"""
        try:
            # Basic info
            pmid_elem = article_elem.find('.//PMID')
            pmid = pmid_elem.text if pmid_elem is not None else None
            
            if not pmid:
                return None
            
            # Title
            title_elem = article_elem.find('.//ArticleTitle')
            title = title_elem.text if title_elem is not None else 'No Title'
            
            # Abstract
            abstract_parts = []
            for abstract_elem in article_elem.findall('.//AbstractText'):
                text = abstract_elem.text or ''
                label = abstract_elem.get('Label', '')
                if label:
                    abstract_parts.append(f"{label}: {text}")
                else:
                    abstract_parts.append(text)
            
            abstract = ' '.join(abstract_parts) if abstract_parts else 'No abstract available'
            
            # Authors
            authors = []
            for author_elem in article_elem.findall('.//Author'):
                last_name = author_elem.find('LastName')
                first_name = author_elem.find('ForeName')
                
                if last_name is not None and first_name is not None:
                    authors.append(f"{first_name.text} {last_name.text}")
                elif last_name is not None:
                    authors.append(last_name.text)
            
            # Journal
            journal_elem = article_elem.find('.//Journal/Title')
            journal = journal_elem.text if journal_elem is not None else None
            
            # Publication date
            pub_date = self._extract_publication_date(article_elem)
            
            # DOI
            doi = None
            for id_elem in article_elem.findall('.//ArticleId'):
                if id_elem.get('IdType') == 'doi':
                    doi = id_elem.text
                    break
            
            # MeSH terms
            mesh_terms = []
            for mesh_elem in article_elem.findall('.//MeshHeading/DescriptorName'):
                if mesh_elem.text:
                    mesh_terms.append(mesh_elem.text)
            
            return {
                'pmid': pmid,
                'title': title,
                'abstract': abstract,
                'authors': authors,
                'journal': journal,
                'publication_date': pub_date,
                'doi': doi,
                'mesh_terms': mesh_terms
            }
            
        except Exception as e:
            self.logger.warning(f"Article extraction failed: {e}")
            return None
    
    def _extract_publication_date(self, article_elem) -> Optional[str]:
        """Extract publication date from article element"""
        try:
            # Try PubDate first
            pub_date_elem = article_elem.find('.//PubDate')
            if pub_date_elem is not None:
                year_elem = pub_date_elem.find('Year')
                month_elem = pub_date_elem.find('Month')
                day_elem = pub_date_elem.find('Day')
                
                if year_elem is not None:
                    year = year_elem.text
                    month = month_elem.text if month_elem is not None else '01'
                    day = day_elem.text if day_elem is not None else '01'
                    
                    # Convert month name to number if needed
                    month_map = {
                        'Jan': '01', 'Feb': '02', 'Mar': '03', 'Apr': '04',
                        'May': '05', 'Jun': '06', 'Jul': '07', 'Aug': '08',
                        'Sep': '09', 'Oct': '10', 'Nov': '11', 'Dec': '12'
                    }
                    
                    if month in month_map:
                        month = month_map[month]
                    elif len(month) == 1:
                        month = f'0{month}'
                    
                    return f"{year}-{month}-{day}"
            
            # Fallback to just year if available
            year_elem = article_elem.find('.//DateCompleted/Year')
            if year_elem is not None:
                return year_elem.text
            
            return None
            
        except Exception:
            return None
    
    def _convert_to_search_results(self, articles: List[Dict[str, Any]]) -> List[SearchResult]:
        """Convert PubMed articles to SearchResult objects"""
        results = []
        
        for i, article in enumerate(articles):
            try:
                pmid = article['pmid']
                url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                
                result = SearchResult(
                    id=f"pubmed_{pmid}",
                    title=article['title'],
                    content=article['abstract'],
                    url=url,
                    source='pubmed',
                    source_type='pubmed',
                    relevance_score=max(0.2, 1.0 - (i * 0.05)),  # Decreasing relevance
                    publication_date=article.get('publication_date'),
                    authors=article.get('authors', []),
                    journal=article.get('journal'),
                    doi=article.get('doi'),
                    pmid=pmid,
                    snippet=article['abstract'][:200] + '...' if len(article['abstract']) > 200 else article['abstract'],
                    metadata={
                        'mesh_terms': article.get('mesh_terms', []),
                        'database': 'pubmed',
                        'article_type': 'research_paper'
                    }
                )
                results.append(result)
                
            except Exception as e:
                self.logger.warning(f"Failed to convert article {i}: {e}")
                continue
        
        return results

class ClinicalTrialsProvider(MedicalAPIProvider):
    """ClinicalTrials.gov API provider"""
    
    def __init__(self, config):
        super().__init__(MedicalDatabase.CLINICALTRIALS, config)
        self.base_url = "https://clinicaltrials.gov/api/query/study_fields"
    
    async def search(
        self, 
        query: str, 
        max_results: int = 20,
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Search ClinicalTrials.gov"""
        start_time = time.time()
        
        try:
            search_query = self._prepare_clinical_trials_query(query, context)
            
            params = {
                'expr': search_query,
                'fields': 'NCTId,BriefTitle,BriefSummary,Condition,InterventionName,Phase,OverallStatus,StartDate,CompletionDate,StudyType',
                'min_rnk': 1,
                'max_rnk': max_results,
                'fmt': 'json'
            }
            
            async with self.session.get(self.base_url, params=params) as response:
                if response.status != 200:
                    raise SearchError(f"ClinicalTrials API error: {response.status}")
                
                data = await response.json()
                results = self._parse_clinical_trials_response(data)
                
                response_time = time.time() - start_time
                self._update_stats(response_time, True)
                
                self.logger.debug(f"ClinicalTrials search returned {len(results)} results in {response_time:.2f}s")
                return results
        
        except Exception as e:
            response_time = time.time() - start_time
            self._update_stats(response_time, False)
            self.logger.error(f"ClinicalTrials search failed: {e}")
            return []
    
    def _prepare_clinical_trials_query(self, query: str, context: Dict[str, Any] = None) -> str:
        """Prepare query for ClinicalTrials.gov"""
        # ClinicalTrials.gov uses a different query syntax
        enhanced_query = query
        
        if context:
            # Filter by study status
            study_filters = self.config.study_filters
            if 'status' in study_filters:
                status_filter = ' AND '.join([f'AREA[OverallStatus]{status}' for status in study_filters['status']])
                enhanced_query += f' AND ({status_filter})'
            
            # Filter by study type
            if 'study_type' in study_filters:
                type_filter = ' AND '.join([f'AREA[StudyType]{study_type}' for study_type in study_filters['study_type']])
                enhanced_query += f' AND ({type_filter})'
        
        return enhanced_query
    
    def _parse_clinical_trials_response(self, data: Dict[str, Any]) -> List[SearchResult]:
        """Parse ClinicalTrials.gov response"""
        results = []
        
        try:
            study_fields = data.get('StudyFieldsResponse', {})
            studies = study_fields.get('StudyFields', [])
            
            for i, study in enumerate(studies):
                try:
                    # Extract study information
                    nct_id = self._get_field_value(study, 'NCTId')
                    title = self._get_field_value(study, 'BriefTitle')
                    summary = self._get_field_value(study, 'BriefSummary')
                    condition = self._get_field_value(study, 'Condition')
                    intervention = self._get_field_value(study, 'InterventionName')
                    phase = self._get_field_value(study, 'Phase')
                    status = self._get_field_value(study, 'OverallStatus')
                    start_date = self._get_field_value(study, 'StartDate')
                    
                    if not nct_id or not title:
                        continue
                    
                    url = f"https://clinicaltrials.gov/ct2/show/{nct_id}"
                    
                    # Create content from available information
                    content_parts = []
                    if summary:
                        content_parts.append(f"Summary: {summary}")
                    if condition:
                        content_parts.append(f"Condition: {condition}")
                    if intervention:
                        content_parts.append(f"Intervention: {intervention}")
                    if phase:
                        content_parts.append(f"Phase: {phase}")
                    if status:
                        content_parts.append(f"Status: {status}")
                    
                    content = ' | '.join(content_parts)
                    
                    result = SearchResult(
                        id=f"clinicaltrials_{nct_id}",
                        title=title,
                        content=content,
                        url=url,
                        source='clinicaltrials.gov',
                        source_type='clinical_trials',
                        relevance_score=max(0.2, 1.0 - (i * 0.04)),
                        publication_date=start_date,
                        snippet=summary[:200] + '...' if summary and len(summary) > 200 else summary,
                        metadata={
                            'nct_id': nct_id,
                            'condition': condition,
                            'intervention': intervention,
                            'phase': phase,
                            'status': status,
                            'database': 'clinical_trials'
                        }
                    )
                    results.append(result)
                    
                except Exception as e:
                    self.logger.warning(f"Failed to parse clinical trial {i}: {e}")
                    continue
            
        except Exception as e:
            self.logger.error(f"Clinical trials response parsing failed: {e}")
        
        return results
    
    def _get_field_value(self, study: Dict[str, Any], field_name: str) -> Optional[str]:
        """Extract field value from study data"""
        try:
            field_data = study.get(field_name, [])
            if isinstance(field_data, list) and field_data:
                return field_data[0] if field_data[0] else None
            elif isinstance(field_data, str):
                return field_data
            return None
        except Exception:
            return None

class DrugBankProvider(MedicalAPIProvider):
    """DrugBank API provider"""
    
    def __init__(self, config):
        super().__init__(MedicalDatabase.DRUGBANK, config)
        self.base_url = "https://go.drugbank.com/api/v1"
    
    async def search(
        self, 
        query: str, 
        max_results: int = 20,
        context: Dict[str, Any] = None
    ) -> List[SearchResult]:
        """Search DrugBank"""
        start_time = time.time()
        
        try:
            # DrugBank requires authentication
            headers = {
                'Authorization': f'Bearer {self.config.api_key.get_secret_value()}',
                'Accept': 'application/json'
            }
            
            # Search for drugs
            search_url = f"{self.base_url}/drugs"
            params = {
                'q': query,
                'limit': max_results
            }
            
            async with self.session.get(search_url, headers=headers, params=params) as response:
                if response.status != 200:
                    raise SearchError(f"DrugBank API error: {response.status}")
                
                data = await response.json()
                results = self._parse_drugbank_response(data, query)
                
                response_time = time.time() - start_time
                self._update_stats(response_time, True)
                
                self.logger.debug(f"DrugBank search returned {len(results)} results in {response_time:.2f}s")
                return results
        
        except Exception as e:
            response_time = time.time() - start_time
            self._update_stats(response_time, False)
            self.logger.error(f"DrugBank search failed: {e}")
            return []
    
    def _parse_drugbank_response(self, data: Dict[str, Any], query: str) -> List[SearchResult]:
        """Parse DrugBank response"""
        results = []
        
        try:
            drugs = data.get('drugs', [])
            
            for i, drug in enumerate(drugs):
                try:
                    drug_id = drug.get('drugbank_id')
                    name = drug.get('name')
                    description = drug.get('description', '')
                    indication = drug.get('indication', '')
                    mechanism = drug.get('mechanism_of_action', '')
                    
                    if not drug_id or not name:
                        continue
                    
                    # Build content from available information
                    content_parts = []
                    if description:
                        content_parts.append(f"Description: {description}")
                    if indication:
                        content_parts.append(f"Indication: {indication}")
                    if mechanism:
                        content_parts.append(f"Mechanism: {mechanism}")
                    
                    content = ' | '.join(content_parts)
                    url = f"https://go.drugbank.com/drugs/{drug_id}"
                    
                    result = SearchResult(
                        id=f"drugbank_{drug_id}",
                        title=name,
                        content=content,
                        url=url,
                        source='drugbank',
                        source_type='drug_database',
                        relevance_score=max(0.3, 1.0 - (i * 0.05)),
                        snippet=description[:200] + '...' if description and len(description) > 200 else description,
                        metadata={
                            'drugbank_id': drug_id,
                            'drug_name': name,
                            'indication': indication,
                            'mechanism_of_action': mechanism,
                            'database': 'drugbank'
                        }
                    )
                    results.append(result)
                    
                except Exception as e:
                    self.logger.warning(f"Failed to parse drug {i}: {e}")
                    continue
            
        except Exception as e:
            self.logger.error(f"DrugBank response parsing failed: {e}")
        
        return results

class MedicalDatabaseEngine:
    """Main medical database search engine coordinator"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.providers: Dict[MedicalDatabase, MedicalAPIProvider] = {}
        self.initialized = False
    
    async def initialize(self):
        """Initialize all available medical database providers"""
        try:
            if self.initialized:
                return
            
            self.logger.info("Initializing medical database engine...")
            
            # Get enabled medical APIs
            enabled_apis = get_enabled_medical_apis()
            
            for database, config in enabled_apis.items():
                try:
                    # Create provider instance
                    if database == MedicalDatabase.PUBMED:
                        provider = PubMedProvider(config)
                    elif database == MedicalDatabase.CLINICALTRIALS:
                        provider = ClinicalTrialsProvider(config)
                    elif database == MedicalDatabase.DRUGBANK:
                        provider = DrugBankProvider(config)
                    else:
                        self.logger.warning(f"Unknown medical database: {database}")
                        continue
                    
                    # Initialize provider
                    await provider.initialize()
                    self.providers[database] = provider
                    
                    self.logger.info(f"Initialized {database.value} provider")
                    
                except Exception as e:
                    self.logger.error(f"Failed to initialize {database.value}: {e}")
                    continue
            
            self.initialized = True
            self.logger.info(f"Medical database engine initialized with {len(self.providers)} providers")
            
        except Exception as e:
            self.logger.error(f"Medical database engine initialization failed: {e}")
            raise SearchError(f"Medical database initialization failed: {e}")
    
    async def search(
        self,
        query: str,
        max_results: int = 20,
        context: Dict[str, Any] = None,
        preferred_databases: List[MedicalDatabase] = None
    ) -> List[SearchResult]:
        """Search medical databases"""
        try:
            if not self.initialized:
                await self.initialize()
            
            # Determine which databases to search
            databases_to_search = self._select_databases(context, preferred_databases)
            
            if not databases_to_search:
                self.logger.warning("No medical databases available for search")
                return []
            
            # Execute searches in parallel
            search_tasks = []
            results_per_db = max(5, max_results // len(databases_to_search))
            
            for database in databases_to_search:
                if database in self.providers:
                    task = self.providers[database].search(
                        query=query,
                        max_results=results_per_db,
                        context=context
                    )
                    search_tasks.append((database, task))
            
            # Gather results
            all_results = []
            for database, task in search_tasks:
                try:
                    results = await task
                    all_results.extend(results)
                    self.logger.debug(f"{database.value} returned {len(results)} results")
                except Exception as e:
                    self.logger.error(f"Search failed for {database.value}: {e}")
                    continue
            
            # Sort by relevance and limit results
            all_results.sort(key=lambda x: x.relevance_score, reverse=True)
            final_results = all_results[:max_results]
            
            self.logger.info(f"Medical database search returned {len(final_results)} total results")
            return final_results
            
        except Exception as e:
            self.logger.error(f"Medical database search failed: {e}")
            return []
    
    def _select_databases(
        self, 
        context: Dict[str, Any] = None, 
        preferred: List[MedicalDatabase] = None
    ) -> List[MedicalDatabase]:
        """Select appropriate databases based on context"""
        if preferred:
            return [db for db in preferred if db in self.providers]
        
        if not context:
            return list(self.providers.keys())
        
        query_type = context.get('query_type', '')
        
        # Query type specific database selection
        if query_type == 'drug_information':
            priority = [MedicalDatabase.DRUGBANK, MedicalDatabase.PUBMED]
        elif query_type in ['treatment', 'clinical_trials']:
            priority = [MedicalDatabase.CLINICALTRIALS, MedicalDatabase.PUBMED]
        elif query_type in ['medical_diagnosis', 'research']:
            priority = [MedicalDatabase.PUBMED, MedicalDatabase.CLINICALTRIALS]
        else:
            priority = [MedicalDatabase.PUBMED, MedicalDatabase.CLINICALTRIALS, MedicalDatabase.DRUGBANK]
        
        # Return available databases in priority order
        return [db for db in priority if db in self.providers]
    
    async def health_check(self) -> Dict[str, Any]:
        """Health check for medical database engine"""
        try:
            health_status = {
                'status': 'healthy',
                'initialized': self.initialized,
                'providers': {}
            }
            
            failed_providers = []
            for database, provider in self.providers.items():
                try:
                    provider_health = await provider.health_check()
                    health_status['providers'][database.value] = provider_health['status']
                    
                    if provider_health['status'] != 'healthy':
                        failed_providers.append(database.value)
                except Exception as e:
                    health_status['providers'][database.value] = 'error'
                    failed_providers.append(database.value)
            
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
        """Close medical database engine"""
        try:
            for provider in self.providers.values():
                await provider.close()
            
            self.providers.clear()
            self.initialized = False
            
            self.logger.info("Medical database engine closed successfully")
            
        except Exception as e:
            self.logger.error(f"Error closing medical database engine: {e}")

if __name__ == "__main__":
    # Test medical database engine
    async def test_medical_apis():
        print("Testing Medical Database APIs...")
        
        try:
            engine = MedicalDatabaseEngine()
            await engine.initialize()
            print("✓ Engine initialized")
            
            # Test health check
            health = await engine.health_check()
            print(f"✓ Health status: {health['status']}")
            print(f"  Available providers: {list(health['providers'].keys())}")
            
            # Test PubMed search
            results = await engine.search(
                query="diabetes treatment metformin",
                max_results=5,
                context={
                    'query_type': 'drug_information',
                    'medical_focus': True
                }
            )
            
            print(f"✓ Medical search: {len(results)} results")
            for i, result in enumerate(results[:3], 1):
                print(f"   {i}. {result.title[:60]}...")
                print(f"      Source: {result.source_type}")
                print(f"      Score: {result.relevance_score:.3f}")
                if result.pmid:
                    print(f"      PMID: {result.pmid}")
            
            await engine.close()
            print("✓ Engine closed successfully")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run test
    # asyncio.run(test_medical_apis())
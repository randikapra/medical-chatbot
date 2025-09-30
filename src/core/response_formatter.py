"""
Response Formatter for Medical Chatbot
Handles response formatting with sources, citations, and medical disclaimers
"""

import asyncio
import re
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime
import json
import uuid

from config import settings
from .query_processor import QueryType
from ..utils.logger import get_logger
from ..utils.exceptions import FormattingError

logger = get_logger(__name__)

@dataclass
class Source:
    """Represents a source with citation information"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    authors: List[str] = field(default_factory=list)
    publication_date: Optional[str] = None
    source_type: str = "document"  # document, web, database
    url: Optional[str] = None
    doi: Optional[str] = None
    pmid: Optional[str] = None
    journal: Optional[str] = None
    snippet: Optional[str] = None
    relevance_score: float = 0.0
    page_number: Optional[int] = None
    section: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_citation(self, style: str = "apa") -> str:
        """Generate citation in specified style"""
        if style.lower() == "apa":
            return self._apa_citation()
        elif style.lower() == "mla":
            return self._mla_citation()
        elif style.lower() == "chicago":
            return self._chicago_citation()
        else:
            return self._basic_citation()
    
    def _apa_citation(self) -> str:
        """Generate APA style citation"""
        parts = []
        
        # Authors
        if self.authors:
            if len(self.authors) == 1:
                parts.append(f"{self.authors[0]}")
            elif len(self.authors) <= 6:
                parts.append(", ".join(self.authors[:-1]) + f", & {self.authors[-1]}")
            else:
                parts.append(", ".join(self.authors[:6]) + ", et al.")
        
        # Date
        if self.publication_date:
            parts.append(f"({self.publication_date})")
        
        # Title
        if self.title:
            parts.append(f"{self.title}")
        
        # Journal/Source
        if self.journal:
            parts.append(f"*{self.journal}*")
        
        # DOI or URL
        if self.doi:
            parts.append(f"https://doi.org/{self.doi}")
        elif self.url:
            parts.append(self.url)
        
        return ". ".join(parts) + "."
    
    def _mla_citation(self) -> str:
        """Generate MLA style citation"""
        parts = []
        
        if self.authors:
            parts.append(f"{self.authors[0]}")
        
        if self.title:
            parts.append(f'"{self.title}"')
        
        if self.journal:
            parts.append(f"*{self.journal}*")
        
        if self.publication_date:
            parts.append(self.publication_date)
        
        if self.url:
            parts.append(f"Web. {datetime.now().strftime('%d %b %Y')}")
        
        return ", ".join(parts) + "."
    
    def _chicago_citation(self) -> str:
        """Generate Chicago style citation"""
        parts = []
        
        if self.authors:
            parts.append(f"{self.authors[0]}")
        
        if self.title:
            parts.append(f'"{self.title}"')
        
        if self.journal:
            parts.append(f"{self.journal}")
        
        if self.publication_date:
            parts.append(f"({self.publication_date})")
        
        if self.url:
            parts.append(f"Accessed {datetime.now().strftime('%B %d, %Y')}")
        
        return ". ".join(parts) + "."
    
    def _basic_citation(self) -> str:
        """Generate basic citation"""
        parts = []
        
        if self.title:
            parts.append(self.title)
        
        if self.authors:
            parts.append(f"by {', '.join(self.authors[:3])}")
        
        if self.publication_date:
            parts.append(f"({self.publication_date})")
        
        return " ".join(parts)

@dataclass
class FormattedResponse:
    """Represents a formatted response with sources"""
    formatted_text: str
    sources: List[Source] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    disclaimers: List[str] = field(default_factory=list)
    confidence: float = 1.0
    word_count: int = 0
    has_medical_disclaimer: bool = False
    formatting_metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'formatted_text': self.formatted_text,
            'sources': [source.__dict__ for source in self.sources],
            'citations': self.citations,
            'disclaimers': self.disclaimers,
            'confidence': self.confidence,
            'word_count': self.word_count,
            'has_medical_disclaimer': self.has_medical_disclaimer,
            'formatting_metadata': self.formatting_metadata
        }

class CitationManager:
    """Manages citations and source references"""
    
    def __init__(self):
        self.citation_style = "apa"  # Default citation style
        self.citation_counter = 0
        
    def add_citations_to_text(self, text: str, sources: List[Source]) -> Tuple[str, List[str]]:
        """Add citation markers to text and return formatted citations"""
        if not sources:
            return text, []
        
        citations = []
        citation_map = {}
        
        # Create citation map
        for i, source in enumerate(sources, 1):
            citation_key = f"[{i}]"
            citation_map[source.id] = citation_key
            citations.append(f"{citation_key} {source.get_citation(self.citation_style)}")
        
        # Add citation markers to text
        # This is a simplified version - in production, you might use more sophisticated matching
        formatted_text = text
        
        for source in sources:
            if source.snippet and source.snippet.strip():
                # Find mentions of the source content
                snippet_words = source.snippet.split()[:10]  # First 10 words
                for words_combo in [snippet_words[:3], snippet_words[:5]]:
                    pattern = r'\b' + r'\s+'.join(re.escape(word) for word in words_combo) + r'\b'
                    if re.search(pattern, formatted_text, re.IGNORECASE):
                        citation_key = citation_map[source.id]
                        formatted_text = re.sub(
                            pattern,
                            lambda m: f"{m.group()} {citation_key}",
                            formatted_text,
                            count=1,
                            flags=re.IGNORECASE
                        )
                        break
        
        return formatted_text, citations

class MedicalDisclaimer:
    """Manages medical disclaimers and warnings"""
    
    def __init__(self):
        self.disclaimers = self._load_disclaimers()
        
    def _load_disclaimers(self) -> Dict[str, str]:
        """Load medical disclaimers"""
        return {
            'general': (
                "**Medical Disclaimer**: This information is for educational purposes only and "
                "should not be used as a substitute for professional medical advice, diagnosis, "
                "or treatment. Always seek the advice of your physician or other qualified health "
                "provider with any questions you may have regarding a medical condition."
            ),
            'emergency': (
                "🚨 **EMERGENCY NOTICE**: If you are experiencing a medical emergency, "
                "please call emergency services (911 in the US) immediately or go to your "
                "nearest emergency room. Do not rely on this chatbot for emergency medical care."
            ),
            'medication': (
                "💊 **Medication Information**: This information about medications is for "
                "educational purposes only. Do not start, stop, or change any medication "
                "without consulting your healthcare provider. Always check with a pharmacist "
                "or doctor about drug interactions and proper dosages."
            ),
            'diagnosis': (
                "🔬 **Diagnostic Information**: The information provided is not intended to "
                "diagnose any condition. Only qualified healthcare professionals can provide "
                "proper diagnosis based on comprehensive evaluation, physical examination, "
                "and appropriate tests."
            ),
            'symptoms': (
                "🩺 **Symptom Information**: Symptoms can have many different causes and may "
                "require professional evaluation. If you are experiencing concerning symptoms, "
                "please consult with a healthcare provider for proper assessment and care."
            )
        }
    
    def get_disclaimer(self, query_type: QueryType, is_emergency: bool = False) -> List[str]:
        """Get appropriate disclaimers for query type"""
        disclaimers = []
        
        if is_emergency:
            disclaimers.append(self.disclaimers['emergency'])
        
        if query_type == QueryType.DRUG_INFORMATION:
            disclaimers.append(self.disclaimers['medication'])
        elif query_type == QueryType.MEDICAL_DIAGNOSIS:
            disclaimers.append(self.disclaimers['diagnosis'])
        elif query_type == QueryType.SYMPTOM_INQUIRY:
            disclaimers.append(self.disclaimers['symptoms'])
        
        # Always add general disclaimer for medical queries
        if query_type in [QueryType.MEDICAL_DIAGNOSIS, QueryType.SYMPTOM_INQUIRY, 
                         QueryType.DRUG_INFORMATION, QueryType.TREATMENT]:
            disclaimers.append(self.disclaimers['general'])
        
        return disclaimers

class ResponseFormatter:
    """Main response formatter for medical chatbot"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.citation_manager = CitationManager()
        self.disclaimer_manager = MedicalDisclaimer()
        
        # Formatting settings
        self.max_response_length = settings.max_tokens_per_request
        self.include_sources_by_default = True
        self.citation_style = "apa"
        
        self.logger.info("Response formatter initialized successfully")
    
    async def format_response(
        self,
        response: str,
        sources: List[Dict[str, Any]],
        query_type: QueryType = QueryType.GENERAL_QUESTION,
        require_sources: bool = True,
        section_number: Optional[int] = None,
        is_emergency: bool = False,
        confidence: float = 1.0
    ) -> FormattedResponse:
        """Format a response with sources, citations, and disclaimers"""
        try:
            self.logger.debug(f"Formatting response for query type: {query_type.value}")
            
            # Convert source dictionaries to Source objects
            source_objects = await self._convert_sources(sources)
            
            # Clean and structure the response
            formatted_text = await self._clean_and_structure_response(response, section_number)
            
            # Add citations if sources are available and required
            citations = []
            if source_objects and (require_sources or self.include_sources_by_default):
                formatted_text, citations = self.citation_manager.add_citations_to_text(
                    formatted_text, source_objects
                )
            
            # Add medical disclaimers
            disclaimers = self.disclaimer_manager.get_disclaimer(query_type, is_emergency)
            
            # Add source section
            if source_objects and require_sources:
                formatted_text = await self._add_sources_section(formatted_text, source_objects)
            
            # Add disclaimers
            if disclaimers:
                formatted_text = await self._add_disclaimers_section(formatted_text, disclaimers)
            
            # Calculate word count
            word_count = len(formatted_text.split())
            
            # Create formatted response
            formatted_response = FormattedResponse(
                formatted_text=formatted_text,
                sources=source_objects,
                citations=citations,
                disclaimers=disclaimers,
                confidence=confidence,
                word_count=word_count,
                has_medical_disclaimer=len(disclaimers) > 0,
                formatting_metadata={
                    'query_type': query_type.value,
                    'section_number': section_number,
                    'is_emergency': is_emergency,
                    'source_count': len(source_objects),
                    'citation_style': self.citation_style,
                    'formatting_timestamp': datetime.now().isoformat()
                }
            )
            
            self.logger.info(f"Formatted response: {word_count} words, {len(source_objects)} sources")
            return formatted_response
            
        except Exception as e:
            self.logger.error(f"Response formatting failed: {e}")
            # Return basic formatted response
            return FormattedResponse(
                formatted_text=response,
                sources=[],
                confidence=confidence,
                word_count=len(response.split()),
                formatting_metadata={'error': str(e)}
            )
    
    async def _convert_sources(self, source_dicts: List[Dict[str, Any]]) -> List[Source]:
        """Convert source dictionaries to Source objects"""
        sources = []
        
        for source_dict in source_dicts:
            try:
                source = Source(
                    title=source_dict.get('title', 'Unknown Source'),
                    authors=source_dict.get('authors', []),
                    publication_date=source_dict.get('publication_date'),
                    source_type=source_dict.get('type', 'document'),
                    url=source_dict.get('url'),
                    doi=source_dict.get('doi'),
                    pmid=source_dict.get('pmid'),
                    journal=source_dict.get('journal'),
                    snippet=source_dict.get('snippet'),
                    relevance_score=source_dict.get('relevance_score', 0.0),
                    page_number=source_dict.get('page_number'),
                    section=source_dict.get('section'),
                    metadata=source_dict.get('metadata', {})
                )
                sources.append(source)
            except Exception as e:
                self.logger.warning(f"Failed to convert source: {e}")
                continue
        
        return sources
    
    async def _clean_and_structure_response(self, response: str, section_number: Optional[int]) -> str:
        """Clean and structure the response text"""
        try:
            # Remove excessive whitespace
            cleaned = re.sub(r'\s+', ' ', response.strip())
            
            # Add section number if provided (for multi-query responses)
            if section_number:
                cleaned = f"**Answer {section_number}:**\n\n{cleaned}"
            
            # Ensure proper paragraph breaks
            cleaned = re.sub(r'\.([A-Z])', r'.\n\n\1', cleaned)
            
            # Format lists if present
            cleaned = await self._format_lists(cleaned)
            
            # Ensure medical terms are properly formatted
            cleaned = await self._format_medical_terms(cleaned)
            
            return cleaned
            
        except Exception as e:
            self.logger.error(f"Response cleaning failed: {e}")
            return response
    
    async def _format_lists(self, text: str) -> str:
        """Format numbered and bulleted lists"""
        try:
            # Convert numbered lists
            text = re.sub(r'(\d+)\.\s*([^.\n]+)', r'\n\1. \2', text)
            
            # Convert bullet points
            text = re.sub(r'[•·]\s*([^.\n]+)', r'\n• \1', text)
            
            return text.strip()
        except Exception:
            return text
    
    async def _format_medical_terms(self, text: str) -> str:
        """Format medical terms and abbreviations"""
        try:
            # This could be expanded with a medical terminology database
            medical_abbreviations = {
                'bp': 'blood pressure (BP)',
                'hr': 'heart rate (HR)',
                'rr': 'respiratory rate (RR)',
                'temp': 'temperature',
                'wbc': 'white blood cell count (WBC)',
                'rbc': 'red blood cell count (RBC)',
                'hgb': 'hemoglobin (Hgb)',
                'hct': 'hematocrit (Hct)'
            }
            
            for abbrev, full_form in medical_abbreviations.items():
                pattern = r'\b' + re.escape(abbrev.upper()) + r'\b'
                text = re.sub(pattern, full_form, text, flags=re.IGNORECASE)
            
            return text
        except Exception:
            return text
    
    async def _add_sources_section(self, text: str, sources: List[Source]) -> str:
        """Add sources section to the response"""
        try:
            if not sources:
                return text
            
            source_section = "\n\n---\n\n**Sources:**\n\n"
            
            for i, source in enumerate(sources, 1):
                citation = source.get_citation(self.citation_style)
                source_section += f"{i}. {citation}\n"
                
                # Add relevance score if available
                if source.relevance_score > 0:
                    source_section += f"   *Relevance: {source.relevance_score:.2f}*\n"
                
                source_section += "\n"
            
            return text + source_section
            
        except Exception as e:
            self.logger.error(f"Failed to add sources section: {e}")
            return text
    
    async def _add_disclaimers_section(self, text: str, disclaimers: List[str]) -> str:
        """Add disclaimers section to the response"""
        try:
            if not disclaimers:
                return text
            
            disclaimer_section = "\n\n---\n\n"
            
            for disclaimer in disclaimers:
                disclaimer_section += f"{disclaimer}\n\n"
            
            return text + disclaimer_section.rstrip()
            
        except Exception as e:
            self.logger.error(f"Failed to add disclaimers section: {e}")
            return text
    
    async def format_multi_response(
        self,
        responses: List[Tuple[str, List[Dict[str, Any]], QueryType]],
        overall_confidence: float = 1.0
    ) -> FormattedResponse:
        """Format multiple responses into a single coherent response"""
        try:
            combined_text_parts = []
            all_sources = []
            all_disclaimers = []
            total_word_count = 0
            
            for i, (response, sources, query_type) in enumerate(responses, 1):
                # Format each individual response
                formatted_part = await self.format_response(
                    response=response,
                    sources=sources,
                    query_type=query_type,
                    section_number=i if len(responses) > 1 else None,
                    require_sources=False  # We'll handle sources at the end
                )
                
                combined_text_parts.append(formatted_part.formatted_text)
                all_sources.extend(formatted_part.sources)
                all_disclaimers.extend(formatted_part.disclaimers)
                total_word_count += formatted_part.word_count
            
            # Combine all parts
            combined_text = "\n\n".join(combined_text_parts)
            
            # Add combined sources section
            if all_sources:
                combined_text = await self._add_sources_section(combined_text, all_sources)
            
            # Add combined disclaimers (remove duplicates)
            unique_disclaimers = list(dict.fromkeys(all_disclaimers))  # Preserve order, remove duplicates
            if unique_disclaimers:
                combined_text = await self._add_disclaimers_section(combined_text, unique_disclaimers)
            
            return FormattedResponse(
                formatted_text=combined_text,
                sources=all_sources,
                disclaimers=unique_disclaimers,
                confidence=overall_confidence,
                word_count=total_word_count,
                has_medical_disclaimer=len(unique_disclaimers) > 0,
                formatting_metadata={
                    'multi_response': True,
                    'response_count': len(responses),
                    'query_types': [qt.value for _, _, qt in responses],
                    'formatting_timestamp': datetime.now().isoformat()
                }
            )
            
        except Exception as e:
            self.logger.error(f"Multi-response formatting failed: {e}")
            # Fallback to simple concatenation
            simple_combined = "\n\n".join([resp for resp, _, _ in responses])
            return FormattedResponse(
                formatted_text=simple_combined,
                word_count=len(simple_combined.split()),
                formatting_metadata={'error': str(e)}
            )
    
    def set_citation_style(self, style: str):
        """Set the citation style (apa, mla, chicago)"""
        if style.lower() in ['apa', 'mla', 'chicago']:
            self.citation_style = style.lower()
            self.citation_manager.citation_style = style.lower()
            self.logger.info(f"Citation style set to: {style.upper()}")
        else:
            self.logger.warning(f"Unknown citation style: {style}")
    
    def get_formatting_stats(self) -> Dict[str, Any]:
        """Get formatting statistics"""
        return {
            'citation_style': self.citation_style,
            'max_response_length': self.max_response_length,
            'include_sources_by_default': self.include_sources_by_default,
            'available_disclaimers': list(self.disclaimer_manager.disclaimers.keys())
        }

# Utility functions
async def create_response_formatter() -> ResponseFormatter:
    """Create and initialize response formatter"""
    return ResponseFormatter()

def create_source(
    title: str,
    authors: List[str] = None,
    url: str = None,
    **kwargs
) -> Source:
    """Create a source object"""
    return Source(
        title=title,
        authors=authors or [],
        url=url,
        **kwargs
    )

async def format_simple_response(
    text: str,
    sources: List[Dict[str, Any]] = None,
    add_disclaimer: bool = True
) -> str:
    """Quick utility to format a simple response"""
    formatter = ResponseFormatter()
    
    query_type = QueryType.GENERAL_QUESTION
    if add_disclaimer:
        query_type = QueryType.MEDICAL_DIAGNOSIS  # This will add medical disclaimers
    
    formatted = await formatter.format_response(
        response=text,
        sources=sources or [],
        query_type=query_type,
        require_sources=bool(sources)
    )
    
    return formatted.formatted_text

if __name__ == "__main__":
    # Test response formatter
    async def test_formatter():
        formatter = ResponseFormatter()
        
        test_response = "Diabetes is a chronic condition that affects how your body processes blood sugar. Common symptoms include increased thirst, frequent urination, and fatigue."
        
        test_sources = [
            {
                'title': 'Diabetes: Symptoms and Causes',
                'authors': ['American Diabetes Association'],
                'url': 'https://diabetes.org/diabetes/symptoms',
                'type': 'web',
                'relevance_score': 0.9
            }
        ]
        
        formatted = await formatter.format_response(
            response=test_response,
            sources=test_sources,
            query_type=QueryType.MEDICAL_DIAGNOSIS,
            require_sources=True
        )
        
        print("Formatted Response:")
        print("=" * 50)
        print(formatted.formatted_text)
        print("\nMetadata:")
        print(json.dumps(formatted.formatting_metadata, indent=2))
    
    # Run test
    # asyncio.run(test_formatter())
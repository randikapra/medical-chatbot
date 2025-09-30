"""
Query Processor for Medical Chatbot
Handles multi-question parsing, intent classification, and entity extraction
"""

import asyncio
import re
import logging
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import uuid
import spacy
from transformers import pipeline, AutoTokenizer, AutoModel
import torch

from config import settings, get_model_config, ModelType
from .memory_manager import ConversationContext
from ..utils.logger import get_logger
from ..utils.exceptions import QueryProcessingError

logger = get_logger(__name__)

class QueryType(str, Enum):
    GENERAL_QUESTION = "general_question"
    MEDICAL_DIAGNOSIS = "medical_diagnosis"
    SYMPTOM_INQUIRY = "symptom_inquiry"
    DRUG_INFORMATION = "drug_information"
    TREATMENT = "treatment"
    EMERGENCY = "emergency"
    IMAGE_ANALYSIS = "image_analysis"
    FOLLOW_UP = "follow_up"
    CLARIFICATION = "clarification"
    COMPARISON = "comparison"

class Intent(str, Enum):
    SEEK_INFORMATION = "seek_information"
    DIAGNOSE_CONDITION = "diagnose_condition"
    MEDICATION_QUERY = "medication_query"
    SYMPTOM_CHECK = "symptom_check"
    EMERGENCY_HELP = "emergency_help"
    IMAGE_INTERPRETATION = "image_interpretation"
    FOLLOW_UP_QUESTION = "follow_up_question"
    REQUEST_CLARIFICATION = "request_clarification"
    COMPARE_OPTIONS = "compare_options"

@dataclass
class Entity:
    """Represents an extracted entity"""
    text: str
    label: str
    start: int
    end: int
    confidence: float = 1.0
    normalized: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ParsedQuery:
    """Represents a parsed query with metadata"""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text: str = ""
    query_type: QueryType = QueryType.GENERAL_QUESTION
    intent: Intent = Intent.SEEK_INFORMATION
    entities: List[Entity] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    priority: str = "normal"
    confidence: float = 1.0
    requires_search: bool = True
    requires_models: List[str] = field(default_factory=list)
    context_dependent: bool = False
    images: List[bytes] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'id': self.id,
            'text': self.text,
            'query_type': self.query_type.value,
            'intent': self.intent.value,
            'entities': [
                {
                    'text': e.text,
                    'label': e.label,
                    'start': e.start,
                    'end': e.end,
                    'confidence': e.confidence,
                    'normalized': e.normalized
                } for e in self.entities
            ],
            'keywords': self.keywords,
            'priority': self.priority,
            'confidence': self.confidence,
            'requires_search': self.requires_search,
            'requires_models': self.requires_models,
            'context_dependent': self.context_dependent,
            'has_images': len(self.images) > 0,
            'metadata': self.metadata
        }

class MedicalNER:
    """Medical Named Entity Recognition"""
    
    def __init__(self):
        self.nlp = None
        self.medical_entities = self._load_medical_entities()
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize NLP models"""
        try:
            # Load spaCy model for general NER
            try:
                self.nlp = spacy.load("en_core_sci_md")  # Medical spaCy model
                logger.info("Loaded medical spaCy model")
            except OSError:
                try:
                    self.nlp = spacy.load("en_core_web_sm")  # Fallback to general model
                    logger.warning("Using general spaCy model - install scispacy for better medical NER")
                except OSError:
                    logger.error("No spaCy model found - NER will be limited")
                    self.nlp = None
            
        except Exception as e:
            logger.error(f"Failed to initialize NER models: {e}")
            self.nlp = None
    
    def _load_medical_entities(self) -> Dict[str, List[str]]:
        """Load medical entity dictionaries"""
        return {
            'symptoms': [
                'fever', 'headache', 'cough', 'fatigue', 'nausea', 'vomiting',
                'diarrhea', 'constipation', 'dizziness', 'chest pain', 'shortness of breath',
                'abdominal pain', 'back pain', 'muscle pain', 'joint pain', 'rash',
                'swelling', 'bleeding', 'bruising', 'weight loss', 'weight gain',
                'insomnia', 'anxiety', 'depression', 'confusion', 'seizures'
            ],
            'body_parts': [
                'head', 'neck', 'chest', 'abdomen', 'back', 'arm', 'leg', 'hand',
                'foot', 'heart', 'lung', 'liver', 'kidney', 'stomach', 'brain',
                'spine', 'knee', 'shoulder', 'hip', 'ankle', 'wrist', 'eye', 'ear'
            ],
            'medications': [
                'aspirin', 'ibuprofen', 'acetaminophen', 'amoxicillin', 'lisinopril',
                'metformin', 'atorvastatin', 'omeprazole', 'levothyroxine', 'amlodipine',
                'insulin', 'warfarin', 'prednisone', 'hydrochlorothiazide', 'metoprolol'
            ],
            'conditions': [
                'diabetes', 'hypertension', 'asthma', 'copd', 'depression', 'anxiety',
                'arthritis', 'osteoporosis', 'cancer', 'heart disease', 'stroke',
                'kidney disease', 'liver disease', 'pneumonia', 'bronchitis', 'flu'
            ],
            'procedures': [
                'surgery', 'biopsy', 'x-ray', 'ct scan', 'mri', 'ultrasound',
                'blood test', 'urine test', 'colonoscopy', 'endoscopy', 'ecg', 'ekg'
            ]
        }
    
    async def extract_entities(self, text: str) -> List[Entity]:
        """Extract medical entities from text"""
        entities = []
        
        try:
            # spaCy NER
            if self.nlp:
                doc = self.nlp(text.lower())
                for ent in doc.ents:
                    entities.append(Entity(
                        text=ent.text,
                        label=ent.label_,
                        start=ent.start_char,
                        end=ent.end_char,
                        confidence=0.9,  # spaCy doesn't provide confidence
                        metadata={'source': 'spacy'}
                    ))
            
            # Dictionary-based entity extraction
            entities.extend(await self._extract_dictionary_entities(text))
            
            # Remove duplicates
            entities = self._deduplicate_entities(entities)
            
            return entities
            
        except Exception as e:
            logger.error(f"Entity extraction failed: {e}")
            return []
    
    async def _extract_dictionary_entities(self, text: str) -> List[Entity]:
        """Extract entities using medical dictionaries"""
        entities = []
        text_lower = text.lower()
        
        for entity_type, entity_list in self.medical_entities.items():
            for entity in entity_list:
                # Find all occurrences
                for match in re.finditer(rf'\b{re.escape(entity)}\b', text_lower):
                    entities.append(Entity(
                        text=match.group(),
                        label=entity_type.upper(),
                        start=match.start(),
                        end=match.end(),
                        confidence=0.8,
                        normalized=entity,
                        metadata={'source': 'dictionary'}
                    ))
        
        return entities
    
    def _deduplicate_entities(self, entities: List[Entity]) -> List[Entity]:
        """Remove duplicate entities"""
        seen = set()
        unique_entities = []
        
        for entity in entities:
            key = (entity.text.lower(), entity.label, entity.start, entity.end)
            if key not in seen:
                seen.add(key)
                unique_entities.append(entity)
        
        return unique_entities

class IntentClassifier:
    """Medical intent classification"""
    
    def __init__(self):
        self.intent_patterns = self._load_intent_patterns()
        self.emergency_keywords = self._load_emergency_keywords()
    
    def _load_intent_patterns(self) -> Dict[Intent, List[str]]:
        """Load intent classification patterns"""
        return {
            Intent.SEEK_INFORMATION: [
                r'what is', r'tell me about', r'explain', r'define', r'information about',
                r'details about', r'learn about', r'understand', r'know about'
            ],
            Intent.DIAGNOSE_CONDITION: [
                r'diagnose', r'what condition', r'what disease', r'what illness',
                r'what\'s wrong', r'symptoms suggest', r'might have', r'could be'
            ],
            Intent.MEDICATION_QUERY: [
                r'medication', r'medicine', r'drug', r'prescription', r'pills',
                r'dosage', r'side effects', r'interactions', r'contraindications'
            ],
            Intent.SYMPTOM_CHECK: [
                r'symptoms', r'experiencing', r'feeling', r'have been having',
                r'signs of', r'symptoms of', r'feel like', r'been feeling'
            ],
            Intent.EMERGENCY_HELP: [
                r'emergency', r'urgent', r'help', r'crisis', r'immediately',
                r'right now', r'asap', r'serious', r'severe', r'critical'
            ],
            Intent.FOLLOW_UP_QUESTION: [
                r'also', r'additionally', r'furthermore', r'what about',
                r'and what', r'another question', r'follow up'
            ],
            Intent.REQUEST_CLARIFICATION: [
                r'clarify', r'explain more', r'what do you mean', r'elaborate',
                r'more details', r'confused', r'don\'t understand'
            ],
            Intent.COMPARE_OPTIONS: [
                r'compare', r'difference between', r'vs', r'versus', r'better',
                r'pros and cons', r'advantages', r'disadvantages', r'which is'
            ]
        }
    
    def _load_emergency_keywords(self) -> List[str]:
        """Load emergency detection keywords"""
        return [
            'chest pain', 'heart attack', 'stroke', 'difficulty breathing',
            'shortness of breath', 'unconscious', 'bleeding heavily', 'severe pain',
            'can\'t breathe', 'choking', 'overdose', 'poisoning', 'allergic reaction',
            'anaphylaxis', 'seizure', 'convulsions', 'suicide', 'self harm'
        ]
    
    async def classify_intent(self, text: str, context: Optional[ConversationContext] = None) -> Intent:
        """Classify the intent of the query"""
        try:
            text_lower = text.lower()
            
            # Check for emergency first
            if await self._is_emergency(text_lower):
                return Intent.EMERGENCY_HELP
            
            # Check for follow-up based on context
            if context and context.messages and len(context.messages) > 0:
                if await self._is_follow_up(text_lower):
                    return Intent.FOLLOW_UP_QUESTION
            
            # Check other intents
            intent_scores = {}
            for intent, patterns in self.intent_patterns.items():
                score = 0
                for pattern in patterns:
                    if re.search(pattern, text_lower):
                        score += 1
                if score > 0:
                    intent_scores[intent] = score
            
            if intent_scores:
                return max(intent_scores, key=intent_scores.get)
            
            # Default intent
            return Intent.SEEK_INFORMATION
            
        except Exception as e:
            logger.error(f"Intent classification failed: {e}")
            return Intent.SEEK_INFORMATION
    
    async def _is_emergency(self, text: str) -> bool:
        """Check if the query is an emergency"""
        for keyword in self.emergency_keywords:
            if keyword in text:
                return True
        return False
    
    async def _is_follow_up(self, text: str) -> bool:
        """Check if the query is a follow-up question"""
        follow_up_indicators = [
            'also', 'additionally', 'what about', 'and what',
            'another question', 'follow up', 'furthermore'
        ]
        return any(indicator in text for indicator in follow_up_indicators)

class QuerySplitter:
    """Splits multi-part queries into individual questions"""
    
    def __init__(self):
        self.question_markers = [
            r'\?', r'also', r'additionally', r'furthermore', r'another question',
            r'what about', r'and what', r'tell me about', r'explain'
        ]
        self.conjunction_patterns = [
            r'\band\b', r'\bor\b', r'\balso\b', r'\bplus\b', r'\badditionally\b'
        ]
    
    async def split_query(self, text: str) -> List[str]:
        """Split a multi-part query into individual questions"""
        try:
            # Simple splitting based on question marks and conjunctions
            parts = []
            
            # First, split on question marks
            question_parts = re.split(r'\?(?!\s*$)', text)
            
            for part in question_parts:
                part = part.strip()
                if not part:
                    continue
                
                # Further split on conjunctions if needed
                sub_parts = await self._split_on_conjunctions(part)
                parts.extend(sub_parts)
            
            # Clean and validate parts
            cleaned_parts = []
            for part in parts:
                part = part.strip().rstrip('?').strip()
                if len(part) > 10:  # Minimum meaningful length
                    # Add question mark back if it's a question
                    if self._is_question(part):
                        part += '?'
                    cleaned_parts.append(part)
            
            return cleaned_parts if cleaned_parts else [text]
            
        except Exception as e:
            logger.error(f"Query splitting failed: {e}")
            return [text]
    
    async def _split_on_conjunctions(self, text: str) -> List[str]:
        """Split text on conjunctions"""
        parts = [text]
        
        for pattern in self.conjunction_patterns:
            new_parts = []
            for part in parts:
                splits = re.split(pattern, part, maxsplit=1)
                if len(splits) > 1:
                    new_parts.extend([s.strip() for s in splits if s.strip()])
                else:
                    new_parts.append(part)
            parts = new_parts
        
        return parts
    
    def _is_question(self, text: str) -> bool:
        """Determine if text is a question"""
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'which', 'is', 'are', 'can', 'could', 'would', 'should']
        text_lower = text.lower().strip()
        return any(text_lower.startswith(word) for word in question_words) or '?' in text

class QueryTypeClassifier:
    """Classifies queries into medical categories"""
    
    def __init__(self):
        self.type_patterns = self._load_type_patterns()
    
    def _load_type_patterns(self) -> Dict[QueryType, List[str]]:
        """Load query type classification patterns"""
        return {
            QueryType.SYMPTOM_INQUIRY: [
                'symptom', 'signs', 'experiencing', 'feeling', 'have been having'
            ],
            QueryType.MEDICAL_DIAGNOSIS: [
                'diagnose', 'condition', 'disease', 'illness', 'disorder', 'syndrome'
            ],
            QueryType.DRUG_INFORMATION: [
                'medication', 'medicine', 'drug', 'prescription', 'pills', 'tablet'
            ],
            QueryType.TREATMENT: [
                'treatment', 'therapy', 'cure', 'remedy', 'heal', 'manage'
            ],
            QueryType.EMERGENCY: [
                'emergency', 'urgent', 'critical', 'severe', 'help', 'crisis'
            ],
            QueryType.IMAGE_ANALYSIS: [
                'image', 'scan', 'x-ray', 'mri', 'ct', 'photo', 'picture'
            ],
            QueryType.COMPARISON: [
                'compare', 'difference', 'vs', 'versus', 'better', 'worse'
            ]
        }
    
    async def classify_type(self, text: str, entities: List[Entity], has_images: bool = False) -> QueryType:
        """Classify the type of medical query"""
        try:
            if has_images:
                return QueryType.IMAGE_ANALYSIS
            
            text_lower = text.lower()
            
            # Check emergency first
            if any(keyword in text_lower for keyword in self.type_patterns[QueryType.EMERGENCY]):
                return QueryType.EMERGENCY
            
            # Score each type
            type_scores = {}
            for query_type, keywords in self.type_patterns.items():
                score = sum(1 for keyword in keywords if keyword in text_lower)
                if score > 0:
                    type_scores[query_type] = score
            
            # Boost scores based on entities
            for entity in entities:
                if entity.label == 'SYMPTOMS':
                    type_scores[QueryType.SYMPTOM_INQUIRY] = type_scores.get(QueryType.SYMPTOM_INQUIRY, 0) + 2
                elif entity.label == 'CONDITIONS':
                    type_scores[QueryType.MEDICAL_DIAGNOSIS] = type_scores.get(QueryType.MEDICAL_DIAGNOSIS, 0) + 2
                elif entity.label == 'MEDICATIONS':
                    type_scores[QueryType.DRUG_INFORMATION] = type_scores.get(QueryType.DRUG_INFORMATION, 0) + 2
            
            if type_scores:
                return max(type_scores, key=type_scores.get)
            
            return QueryType.GENERAL_QUESTION
            
        except Exception as e:
            logger.error(f"Query type classification failed: {e}")
            return QueryType.GENERAL_QUESTION

class QueryProcessor:
    """Main query processing orchestrator"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Initialize components
        self.ner = MedicalNER()
        self.intent_classifier = IntentClassifier()
        self.query_splitter = QuerySplitter()
        self.type_classifier = QueryTypeClassifier()
        
        self.logger.info("Query processor initialized successfully")
    
    async def parse_message(
        self,
        message: str,
        context: Optional[ConversationContext] = None,
        images: List[bytes] = None
    ) -> List[ParsedQuery]:
        """Parse a message into structured queries"""
        try:
            images = images or []
            self.logger.debug(f"Processing message: '{message[:100]}...'")
            
            # Split multi-part queries
            query_parts = await self.query_splitter.split_query(message)
            self.logger.info(f"Split message into {len(query_parts)} parts")
            
            parsed_queries = []
            for i, query_text in enumerate(query_parts):
                parsed_query = await self._process_single_query(
                    query_text, context, images if i == 0 else []
                )
                parsed_queries.append(parsed_query)
            
            # Post-process queries
            parsed_queries = await self._post_process_queries(parsed_queries, context)
            
            return parsed_queries
            
        except Exception as e:
            self.logger.error(f"Message parsing failed: {e}")
            # Return fallback query
            fallback_query = ParsedQuery(
                text=message,
                query_type=QueryType.GENERAL_QUESTION,
                intent=Intent.SEEK_INFORMATION,
                images=images or [],
                metadata={'error': str(e)}
            )
            return [fallback_query]
    
    async def _process_single_query(
        self,
        query_text: str,
        context: Optional[ConversationContext],
        images: List[bytes]
    ) -> ParsedQuery:
        """Process a single query"""
        try:
            # Extract entities
            entities = await self.ner.extract_entities(query_text)
            
            # Classify intent
            intent = await self.intent_classifier.classify_intent(query_text, context)
            
            # Classify query type
            query_type = await self.type_classifier.classify_type(
                query_text, entities, bool(images)
            )
            
            # Extract keywords
            keywords = await self._extract_keywords(query_text, entities)
            
            # Determine priority
            priority = await self._determine_priority(query_type, intent, query_text)
            
            # Determine required models
            required_models = await self._determine_required_models(query_type, intent, bool(images))
            
            # Check if context-dependent
            context_dependent = await self._is_context_dependent(query_text, intent)
            
            return ParsedQuery(
                text=query_text,
                query_type=query_type,
                intent=intent,
                entities=entities,
                keywords=keywords,
                priority=priority,
                confidence=0.9,  # TODO: Calculate actual confidence
                requires_search=await self._requires_search(query_type, intent),
                requires_models=required_models,
                context_dependent=context_dependent,
                images=images,
                metadata={
                    'processing_timestamp': asyncio.get_event_loop().time(),
                    'entity_count': len(entities),
                    'keyword_count': len(keywords)
                }
            )
            
        except Exception as e:
            self.logger.error(f"Single query processing failed: {e}")
            return ParsedQuery(
                text=query_text,
                images=images,
                metadata={'error': str(e)}
            )
    
    async def _extract_keywords(self, text: str, entities: List[Entity]) -> List[str]:
        """Extract important keywords from text"""
        try:
            keywords = []
            
            # Add entity texts as keywords
            for entity in entities:
                if entity.normalized:
                    keywords.append(entity.normalized)
                else:
                    keywords.append(entity.text.lower())
            
            # Extract important words (basic implementation)
            words = re.findall(r'\b\w+\b', text.lower())
            
            # Medical keywords
            medical_keywords = []
            for word in words:
                if len(word) > 3 and word not in ['what', 'how', 'when', 'where', 'why', 'the', 'and', 'for', 'are', 'with']:
                    medical_keywords.append(word)
            
            keywords.extend(medical_keywords[:10])  # Limit keywords
            
            return list(set(keywords))  # Remove duplicates
            
        except Exception as e:
            self.logger.error(f"Keyword extraction failed: {e}")
            return []
    
    async def _determine_priority(self, query_type: QueryType, intent: Intent, text: str) -> str:
        """Determine query priority"""
        if query_type == QueryType.EMERGENCY or intent == Intent.EMERGENCY_HELP:
            return "emergency"
        
        urgent_keywords = ['urgent', 'severe', 'serious', 'pain', 'bleeding', 'difficulty breathing']
        if any(keyword in text.lower() for keyword in urgent_keywords):
            return "high"
        
        return "normal"
    
    async def _determine_required_models(self, query_type: QueryType, intent: Intent, has_images: bool) -> List[str]:
        """Determine which models are needed for this query"""
        required_models = []
        
        if has_images:
            required_models.append("vision_medical")
        
        if query_type == QueryType.MEDICAL_DIAGNOSIS:
            required_models.extend(["local_llama_medical", "gemini_pro"])
        elif query_type == QueryType.DRUG_INFORMATION:
            required_models.extend(["claude_sonnet", "local_llama_medical"])
        elif query_type == QueryType.EMERGENCY:
            required_models.extend(["local_llama_medical", "openai_gpt4", "gemini_pro"])
        else:
            required_models.append("local_llama_7b")
        
        return required_models
    
    async def _is_context_dependent(self, text: str, intent: Intent) -> bool:
        """Check if query depends on conversation context"""
        context_indicators = [
            'it', 'this', 'that', 'they', 'them', 'also', 'too',
            'as well', 'additionally', 'furthermore', 'what about'
        ]
        
        return (
            intent == Intent.FOLLOW_UP_QUESTION or
            any(indicator in text.lower() for indicator in context_indicators)
        )
    
    async def _requires_search(self, query_type: QueryType, intent: Intent) -> bool:
        """Determine if query requires external search"""
        search_requiring_types = [
            QueryType.DRUG_INFORMATION,
            QueryType.TREATMENT,
            QueryType.EMERGENCY
        ]
        
        return query_type in search_requiring_types or intent == Intent.EMERGENCY_HELP
    
    async def _post_process_queries(
        self,
        queries: List[ParsedQuery],
        context: Optional[ConversationContext]
    ) -> List[ParsedQuery]:
        """Post-process parsed queries"""
        try:
            # Link context-dependent queries
            for query in queries:
                if query.context_dependent and context:
                    query.metadata['context_summary'] = context.get_context_summary()
                    query.metadata['recent_topics'] = context.current_topics[-3:] if context.current_topics else []
            
            # Adjust priorities based on query relationships
            emergency_queries = [q for q in queries if q.priority == "emergency"]
            if emergency_queries:
                for query in queries:
                    if query not in emergency_queries:
                        query.priority = "high"  # Elevate all queries if any are emergency
            
            return queries
            
        except Exception as e:
            self.logger.error(f"Post-processing failed: {e}")
            return queries

# Utility functions
async def create_query_processor() -> QueryProcessor:
    """Create and initialize query processor"""
    return QueryProcessor()

def create_parsed_query(
    text: str,
    query_type: QueryType = QueryType.GENERAL_QUESTION,
    intent: Intent = Intent.SEEK_INFORMATION,
    **kwargs
) -> ParsedQuery:
    """Create a parsed query with defaults"""
    return ParsedQuery(
        text=text,
        query_type=query_type,
        intent=intent,
        **kwargs
    )

if __name__ == "__main__":
    # Test query processor
    async def test_query_processor():
        processor = QueryProcessor()
        
        test_message = "What are the symptoms of diabetes? Also, what medications are commonly prescribed for it?"
        
        queries = await processor.parse_message(test_message)
        
        print(f"Parsed {len(queries)} queries:")
        for i, query in enumerate(queries, 1):
            print(f"\nQuery {i}:")
            print(f"  Text: {query.text}")
            print(f"  Type: {query.query_type.value}")
            print(f"  Intent: {query.intent.value}")
            print(f"  Entities: {[e.text for e in query.entities]}")
            print(f"  Keywords: {query.keywords}")
            print(f"  Priority: {query.priority}")
    
    # Run test
    # asyncio.run(test_query_processor()) = True
    # asyncio.run(test_query_processor())
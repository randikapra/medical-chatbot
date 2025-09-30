"""
Medical Text Preprocessor for Medical Chatbot
Handles text cleaning, normalization, and medical-specific preprocessing
"""

import asyncio
import logging
import re
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime
import unicodedata

from config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)

class MedicalTextPreprocessor:
    """Preprocessor specialized for medical texts"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Medical abbreviations and expansions
        self.medical_abbreviations = {
            # Vital signs
            'bp': 'blood pressure',
            'hr': 'heart rate', 
            'rr': 'respiratory rate',
            'temp': 'temperature',
            'spo2': 'oxygen saturation',
            
            # Laboratory values
            'wbc': 'white blood cell count',
            'rbc': 'red blood cell count',
            'hgb': 'hemoglobin',
            'hct': 'hematocrit',
            'plt': 'platelet count',
            'bun': 'blood urea nitrogen',
            'cr': 'creatinine',
            'gfr': 'glomerular filtration rate',
            'alt': 'alanine transaminase',
            'ast': 'aspartate transaminase',
            'ldh': 'lactate dehydrogenase',
            'cpk': 'creatine phosphokinase',
            'ck': 'creatine kinase',
            
            # Electrolytes
            'na': 'sodium',
            'k': 'potassium', 
            'cl': 'chloride',
            'co2': 'carbon dioxide',
            'ca': 'calcium',
            'mg': 'magnesium',
            'phos': 'phosphorus',
            
            # Medical procedures
            'ecg': 'electrocardiogram',
            'ekg': 'electrocardiogram',
            'eeg': 'electroencephalogram',
            'ct': 'computed tomography',
            'mri': 'magnetic resonance imaging',
            'pet': 'positron emission tomography',
            'cxr': 'chest x-ray',
            'echo': 'echocardiogram',
            'us': 'ultrasound',
            
            # Medical specialties
            'ent': 'otolaryngology',
            'obgyn': 'obstetrics and gynecology',
            'ortho': 'orthopedics',
            'neuro': 'neurology',
            'psych': 'psychiatry',
            'derm': 'dermatology',
            'onc': 'oncology',
            
            # Common medical terms
            'dx': 'diagnosis',
            'tx': 'treatment',
            'rx': 'prescription',
            'hx': 'history',
            'sx': 'symptoms',
            'pe': 'physical examination',
            'cc': 'chief complaint',
            'hpi': 'history of present illness',
            'pmh': 'past medical history',
            'psh': 'past surgical history',
            'fhx': 'family history',
            'shx': 'social history',
            'ros': 'review of systems',
            'nkda': 'no known drug allergies',
            'nka': 'no known allergies',
            'sob': 'shortness of breath',
            'cp': 'chest pain',
            'abd': 'abdominal',
            'ext': 'extremities',
            'neuro': 'neurological',
            'heent': 'head eyes ears nose throat',
            'gi': 'gastrointestinal',
            'gu': 'genitourinary',
            'cv': 'cardiovascular',
            'resp': 'respiratory',
            'ms': 'musculoskeletal',
            'stemi': 'ST elevation myocardial infarction',
            'nstemi': 'non-ST elevation myocardial infarction',
            
            # Units and measurements
            'mgdl': 'milligrams per deciliter',
            'mmoll': 'millimoles per liter',
            'mgl': 'milligrams per liter',
            'ul': 'units per liter',
            'mmhg': 'millimeters of mercury',
            'bpm': 'beats per minute',
            'kgm2': 'kilograms per square meter',
            'mlmin': 'milliliters per minute',
            'gdl': 'grams per deciliter',
            'mcg': 'micrograms',
            'iu': 'international units',
            
            # Time abbreviations
            'qd': 'once daily',
            'bid': 'twice daily', 
            'tid': 'three times daily',
            'qid': 'four times daily',
            'q4h': 'every 4 hours',
            'q6h': 'every 6 hours',
            'q8h': 'every 8 hours',
            'q12h': 'every 12 hours',
            'prn': 'as needed',
            'ac': 'before meals',
            'pc': 'after meals',
            'hs': 'at bedtime',
            'stat': 'immediately',
            
            # Routes of administration
            'po': 'by mouth',
            'iv': 'intravenous',
            'im': 'intramuscular',
            'sq': 'subcutaneous',
            'sl': 'sublingual',
            'pr': 'per rectum',
            'top': 'topical',
            'inh': 'inhaled',
            'gtts': 'drops',
            'oint': 'ointment',
            'tab': 'tablet',
            'cap': 'capsule',
            'supp': 'suppository',
            
            # Additional common abbreviations
            'yo': 'year old',
            'yom': 'year old male',
            'yof': 'year old female',
            'w': 'with',
            'wo': 'without',
            'assoc': 'associated',
            'pt': 'patient',
            'pts': 'patients',
            'nv': 'nausea and vomiting',
            'larm': 'left arm',
            'rarm': 'right arm'
        }
        
        # Medical unit normalizations
        self.unit_normalizations = [
            (r'\bmg/dL\b', 'milligrams per deciliter'),
            (r'\bmmol/L\b', 'millimoles per liter'),
            (r'\bmg/L\b', 'milligrams per liter'),
            (r'\bU/L\b', 'units per liter'),
            (r'\bmmHg\b', 'millimeters of mercury'),
            (r'\bbpm\b', 'beats per minute'),
            (r'\bkg/m²\b', 'kilograms per square meter'),
            (r'\bkg/m2\b', 'kilograms per square meter'),
            (r'\bmL/min\b', 'milliliters per minute'),
            (r'\bg/dL\b', 'grams per deciliter'),
            (r'\bmcg\b', 'micrograms'),
            (r'\bIU\b', 'international units')
        ]
        
        # Patterns for cleaning
        self.cleaning_patterns = [
            # Remove page numbers
            (r'Page \d+ of \d+', ''),
            (r'\[Page \d+\]', ''),
            
            # Remove header/footer patterns  
            (r'^.*?CONFIDENTIAL.*?$', '', re.MULTILINE),
            (r'^.*?DRAFT.*?$', '', re.MULTILINE),
            
            # Fix common OCR errors
            (r'\bl\b', 'I'),  # Common l/I confusion
            (r'\b0(?=\d)', 'O'),  # 0/O confusion in medical IDs
            (r'rn\b', 'm'),  # Common rn/m confusion
            (r'vv', 'w'),  # vv/w confusion
            
            # Normalize whitespace
            (r'\s+', ' '),
            (r'\n\s*\n\s*\n+', '\n\n'),  # Multiple newlines
            
            # Remove excessive punctuation
            (r'\.{3,}', '...'),
            (r'-{3,}', '---'),
            
            # Fix spacing around punctuation
            (r'\s*([,.;:])\s*', r'\1 '),
            (r'\s*([!?])\s*', r'\1 ')
        ]
        
        # Medical section headers
        self.medical_sections = {
            'chief_complaint': ['chief complaint', 'cc:', 'presenting complaint'],
            'history_present_illness': ['history of present illness', 'hpi:', 'present illness'],
            'past_medical_history': ['past medical history', 'pmh:', 'medical history'],
            'medications': ['medications:', 'current medications', 'meds:'],
            'allergies': ['allergies:', 'drug allergies', 'nkda', 'nka'],
            'social_history': ['social history', 'shx:', 'social hx'],
            'family_history': ['family history', 'fhx:', 'family hx'],
            'physical_exam': ['physical examination', 'physical exam', 'pe:'],
            'assessment': ['assessment:', 'impression:', 'diagnosis:'],
            'plan': ['plan:', 'treatment plan', 'recommendations:']
        }
    
    async def preprocess_medical_text(
        self, 
        text: str,
        preserve_structure: bool = True,
        expand_abbreviations: bool = True,
        normalize_units: bool = True,
        clean_text: bool = True
    ) -> str:
        """
        Preprocess medical text with various cleaning and normalization options
        """
        try:
            if not text or not text.strip():
                return ""
            
            processed_text = text
            
            # Step 1: Unicode normalization
            processed_text = unicodedata.normalize('NFKD', processed_text)
            
            # Step 2: Basic text cleaning
            if clean_text:
                processed_text = await self._clean_text(processed_text)
            
            # Step 3: Expand medical abbreviations
            if expand_abbreviations:
                processed_text = await self._expand_abbreviations(processed_text)
            
            # Step 4: Normalize medical units
            if normalize_units:
                processed_text = await self._normalize_units(processed_text)
            
            # Step 5: Structure preservation
            if preserve_structure:
                processed_text = await self._preserve_medical_structure(processed_text)
            
            # Step 6: Final cleanup
            processed_text = await self._final_cleanup(processed_text)
            
            self.logger.debug(f"Preprocessed text: {len(text)} -> {len(processed_text)} characters")
            return processed_text
            
        except Exception as e:
            self.logger.error(f"Text preprocessing failed: {e}")
            return text  # Return original text if preprocessing fails
    
    async def _clean_text(self, text: str) -> str:
        """Apply basic text cleaning patterns"""
        try:
            cleaned_text = text
            
            # Apply cleaning patterns
            for pattern_data in self.cleaning_patterns:
                if len(pattern_data) == 3:
                    pattern, replacement, flags = pattern_data
                    cleaned_text = re.sub(pattern, replacement, cleaned_text, flags=flags)
                else:
                    pattern, replacement = pattern_data
                    cleaned_text = re.sub(pattern, replacement, cleaned_text)
            
            return cleaned_text.strip()
            
        except Exception as e:
            self.logger.error(f"Text cleaning failed: {e}")
            return text
    
    async def _expand_abbreviations(self, text: str) -> str:
        """Expand medical abbreviations"""
        try:
            expanded_text = text
            
            # Sort abbreviations by length (longest first) to avoid partial replacements
            sorted_abbreviations = sorted(
                self.medical_abbreviations.items(), 
                key=lambda x: len(x[0]), 
                reverse=True
            )
            
            for abbrev, expansion in sorted_abbreviations:
                # Handle special cases with slashes and special characters
                if '/' in abbrev:
                    # For abbreviations like "ob/gyn", escape the slash
                    pattern = r'\b' + re.escape(abbrev) + r'\b'
                    expanded_text = re.sub(pattern, expansion, expanded_text, flags=re.IGNORECASE)
                else:
                    # Use word boundaries for regular abbreviations
                    pattern = r'\b' + re.escape(abbrev.upper()) + r'\b'
                    expanded_text = re.sub(pattern, expansion, expanded_text, flags=re.IGNORECASE)
                    
                    # Also handle lowercase versions
                    pattern = r'\b' + re.escape(abbrev.lower()) + r'\b'
                    expanded_text = re.sub(pattern, expansion, expanded_text)
            
            return expanded_text
            
        except Exception as e:
            self.logger.error(f"Abbreviation expansion failed: {e}")
            return text
    
    async def _normalize_units(self, text: str) -> str:
        """Normalize medical units and measurements"""
        try:
            normalized_text = text
            
            for pattern, replacement in self.unit_normalizations:
                normalized_text = re.sub(
                    pattern, 
                    replacement, 
                    normalized_text, 
                    flags=re.IGNORECASE
                )
            
            return normalized_text
            
        except Exception as e:
            self.logger.error(f"Unit normalization failed: {e}")
            return text
    
    async def _preserve_medical_structure(self, text: str) -> str:
        """Preserve medical document structure by identifying sections"""
        try:
            # This is a simplified version - could be enhanced with more sophisticated parsing
            structured_text = text
            
            # Add section markers for common medical sections
            for section_type, headers in self.medical_sections.items():
                for header in headers:
                    # Look for section headers and ensure proper formatting
                    pattern = r'(?i)^' + re.escape(header) + r'(\s*:?\s*)'
                    replacement = f"\n\n{header.title()}:\n"
                    structured_text = re.sub(
                        pattern, 
                        replacement, 
                        structured_text, 
                        flags=re.MULTILINE
                    )
            
            return structured_text
            
        except Exception as e:
            self.logger.error(f"Structure preservation failed: {e}")
            return text
    
    async def _final_cleanup(self, text: str) -> str:
        """Final text cleanup and normalization"""
        try:
            # Remove excessive whitespace
            cleaned = re.sub(r'\s+', ' ', text)
            
            # Fix paragraph spacing
            cleaned = re.sub(r'\n\s*\n\s*\n+', '\n\n', cleaned)
            
            # Ensure sentences end properly
            cleaned = re.sub(r'([.!?])\s*([A-Z])', r'\1 \2', cleaned)
            
            # Remove leading/trailing whitespace
            cleaned = cleaned.strip()
            
            return cleaned
            
        except Exception as e:
            self.logger.error(f"Final cleanup failed: {e}")
            return text
    
    async def extract_medical_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract medical entities from preprocessed text"""
        try:
            entities = {
                'medications': [],
                'conditions': [],
                'procedures': [],
                'symptoms': [],
                'measurements': []
            }
            
            text_lower = text.lower()
            
            # Simple pattern-based extraction (in production, use medical NER)
            
            # Medications (look for common patterns)
            medication_patterns = [
                r'\b\w*cillin\b',  # Antibiotics ending in cillin
                r'\b\w*pril\b',    # ACE inhibitors
                r'\b\w*sartan\b',  # ARBs
                r'\b\w*statin\b',  # Statins
                r'\b\w*olol\b',    # Beta blockers
                r'\bmetformin\b', r'\binsulin\b', r'\baspirin\b', r'\basa\b'
            ]
            
            for pattern in medication_patterns:
                matches = re.findall(pattern, text_lower)
                entities['medications'].extend(matches)
            
            # Conditions (simplified patterns)
            condition_patterns = [
                r'\bdiabetes\b', r'\bhypertension\b', r'\basthma\b',
                r'\bpneumonia\b', r'\bstroke\b', r'\bheart attack\b',
                r'\bcancer\b', r'\binfection\b', r'\bmyocardial infarction\b',
                r'\bstemi\b', r'\bnstemi\b'
            ]
            
            for pattern in condition_patterns:
                matches = re.findall(pattern, text_lower)
                entities['conditions'].extend(matches)
            
            # Procedures
            procedure_patterns = [
                r'\becg\b', r'\bekg\b', r'\bmri\b', r'\bct\b', r'\bultrasound\b',
                r'\bx-ray\b', r'\bblood test\b', r'\bbiopsy\b'
            ]
            
            for pattern in procedure_patterns:
                matches = re.findall(pattern, text_lower)
                entities['procedures'].extend(matches)
            
            # Symptoms
            symptom_patterns = [
                r'\bchest pain\b', r'\bshortness of breath\b', r'\bfever\b',
                r'\bheadache\b', r'\bnausea\b', r'\bvomiting\b', r'\bdizziness\b'
            ]
            
            for pattern in symptom_patterns:
                matches = re.findall(pattern, text_lower)
                entities['symptoms'].extend(matches)
            
            # Measurements (vital signs, lab values)
            measurement_patterns = [
                r'\d+/\d+\s*(?:mmhg|millimeters of mercury)',  # Blood pressure
                r'\d+\s*(?:bpm|beats per minute)',       # Heart rate
                r'\d+\.?\d*\s*(?:mg/dl|milligrams per deciliter)', # Lab values
                r'\d+\.?\d*\s*(?:g/dl|grams per deciliter)',
                r'\d+\s*kg',        # Weight
                r'\d+\s*cm'         # Height
            ]
            
            for pattern in measurement_patterns:
                matches = re.findall(pattern, text_lower)
                entities['measurements'].extend(matches)
            
            # Remove duplicates and empty strings
            for key in entities:
                entities[key] = [item for item in list(set(entities[key])) if item.strip()]
            
            return entities
            
        except Exception as e:
            self.logger.error(f"Entity extraction failed: {e}")
            return {
                'medications': [],
                'conditions': [],
                'procedures': [],
                'symptoms': [],
                'measurements': []
            }
    
    async def segment_by_medical_sections(self, text: str) -> Dict[str, str]:
        """Segment text by medical sections"""
        try:
            sections = {}
            current_section = 'general'
            current_content = []
            
            lines = text.split('\n')
            
            for line in lines:
                line_lower = line.lower().strip()
                
                # Check if line is a section header
                section_found = False
                for section_type, headers in self.medical_sections.items():
                    for header in headers:
                        if line_lower.startswith(header.lower()):
                            # Save previous section
                            if current_content:
                                sections[current_section] = '\n'.join(current_content).strip()
                            
                            # Start new section
                            current_section = section_type
                            current_content = []
                            section_found = True
                            break
                    if section_found:
                        break
                
                if not section_found and line.strip():
                    current_content.append(line)
            
            # Save last section
            if current_content:
                sections[current_section] = '\n'.join(current_content).strip()
            
            return sections
            
        except Exception as e:
            self.logger.error(f"Section segmentation failed: {e}")
            return {'general': text}
    
    async def validate_medical_text(self, text: str) -> Dict[str, Any]:
        """Validate medical text quality and completeness"""
        try:
            validation_result = {
                'is_valid': True,
                'issues': [],
                'quality_score': 1.0,
                'statistics': {}
            }
            
            if not text or len(text.strip()) < 10:
                validation_result['is_valid'] = False
                validation_result['issues'].append('Text too short')
                validation_result['quality_score'] = 0.0
                return validation_result
            
            # Calculate statistics
            char_count = len(text)
            word_count = len(text.split())
            sentence_count = len(re.findall(r'[.!?]+', text))
            
            validation_result['statistics'] = {
                'character_count': char_count,
                'word_count': word_count,
                'sentence_count': sentence_count,
                'avg_word_length': char_count / max(1, word_count),
                'avg_sentence_length': word_count / max(1, sentence_count)
            }
            
            # Quality checks
            quality_score = 1.0
            
            # Check for reasonable word length
            avg_word_length = char_count / max(1, word_count)
            if avg_word_length < 3 or avg_word_length > 15:
                validation_result['issues'].append('Unusual average word length')
                quality_score -= 0.2
            
            # Check for medical content
            medical_indicators = [
                'patient', 'diagnosis', 'treatment', 'medical', 'clinical',
                'symptom', 'condition', 'medication', 'therapy', 'doctor'
            ]
            
            text_lower = text.lower()
            medical_count = sum(1 for indicator in medical_indicators if indicator in text_lower)
            
            if medical_count == 0:
                validation_result['issues'].append('No medical indicators found')
                quality_score -= 0.3
            elif medical_count < 2:
                validation_result['issues'].append('Few medical indicators')
                quality_score -= 0.1
            
            # Check for proper sentence structure
            if sentence_count == 0:
                validation_result['issues'].append('No complete sentences found')
                quality_score -= 0.3
            
            validation_result['quality_score'] = max(0.0, quality_score)
            
            if validation_result['quality_score'] < 0.3:
                validation_result['is_valid'] = False
            
            return validation_result
            
        except Exception as e:
            self.logger.error(f"Text validation failed: {e}")
            return {
                'is_valid': False,
                'issues': [f'Validation error: {str(e)}'],
                'quality_score': 0.0,
                'statistics': {}
            }

# Utility functions
async def preprocess_medical_text(
    text: str,
    preserve_structure: bool = True,
    expand_abbreviations: bool = True
) -> str:
    """Quick utility to preprocess medical text"""
    preprocessor = MedicalTextPreprocessor()
    return await preprocessor.preprocess_medical_text(
        text, preserve_structure, expand_abbreviations
    )

async def extract_medical_entities(text: str) -> Dict[str, List[str]]:
    """Quick utility to extract medical entities"""
    preprocessor = MedicalTextPreprocessor()
    return await preprocessor.extract_medical_entities(text)

async def validate_medical_text(text: str) -> Dict[str, Any]:
    """Quick utility to validate medical text"""
    preprocessor = MedicalTextPreprocessor()
    return await preprocessor.validate_medical_text(text)

if __name__ == "__main__":
    # Test preprocessor
    async def test_preprocessor():
        print("Testing Medical Text Preprocessor...")
        
        try:
            preprocessor = MedicalTextPreprocessor()
            
            # Test text with medical abbreviations and issues
            test_text = """
            CC: 45 y/o M w/ CP and SOB
            HPI: Pt reports acute onset CP radiating to L arm. Assoc w/ diaphoresis and N/V.
            PE: BP 150/90 mmHg, HR 110 bpm, RR 22, Temp 98.6°F
            Labs: WBC 12.5, Hgb 10.2 g/dL, Plt 350, BUN 25 mg/dL, Cr 1.2 mg/dL
            EKG: ST elevation in leads II, III, aVF
            Dx: Inferior STEMI
            Tx: ASA 325mg PO, Metoprolol 25mg PO BID
            """
            
            # Test preprocessing
            processed = await preprocessor.preprocess_medical_text(test_text)
            print(f"✓ Preprocessing completed")
            print(f"Original length: {len(test_text)}")
            print(f"Processed length: {len(processed)}")
            
            # Show a portion of processed text
            print(f"\nProcessed text sample:")
            print(processed[:300] + "...")
            
            # Test entity extraction
            entities = await preprocessor.extract_medical_entities(processed)
            print(f"\n✓ Entity extraction: {len(entities)} entity types")
            for entity_type, items in entities.items():
                if items:
                    print(f"  {entity_type}: {items[:3]}...")  # Show first 3
            
            # Test validation
            validation = await preprocessor.validate_medical_text(processed)
            print(f"\n✓ Validation: {'VALID' if validation['is_valid'] else 'INVALID'}")
            print(f"  Quality score: {validation['quality_score']:.2f}")
            print(f"  Issues: {len(validation['issues'])}")
            
            # Test section segmentation
            sections = await preprocessor.segment_by_medical_sections(processed)
            print(f"\n✓ Section segmentation: {len(sections)} sections")
            print(f"  Sections: {list(sections.keys())}")
            
            print("\n🎉 Preprocessor test completed successfully!")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run test
    # asyncio.run(test_preprocessor())
"""
Medical PDF Processor for Medical Chatbot
Handles PDF text extraction, OCR, metadata extraction, and medical document processing
"""

import asyncio
import logging
import time
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from datetime import datetime
import hashlib
import re
import json

try:
    import PyPDF2
    import pdfplumber
    from pdf2image import convert_from_bytes, convert_from_path
    import pytesseract
    from PIL import Image
    import fitz  # PyMuPDF
    PDF_LIBRARIES_AVAILABLE = True
except ImportError as e:
    PyPDF2 = None
    pdfplumber = None
    convert_from_bytes = None
    convert_from_path = None
    pytesseract = None
    Image = None
    fitz = None
    PDF_LIBRARIES_AVAILABLE = False
    missing_lib = str(e)

from config import settings
from ..utils.logger import get_logger
from ..utils.exceptions import ProcessingError, ConfigurationError

logger = get_logger(__name__)

@dataclass
class PDFMetadata:
    """Metadata extracted from PDF"""
    title: str
    authors: List[str]
    subject: str
    creator: str
    producer: str
    creation_date: Optional[datetime]
    modification_date: Optional[datetime]
    page_count: int
    file_size: int
    language: str
    keywords: List[str]
    doi: Optional[str]
    pmid: Optional[str]
    journal: Optional[str]
    publication_date: Optional[str]
    medical_specialty: Optional[str]
    document_type: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'title': self.title,
            'authors': self.authors,
            'subject': self.subject,
            'creator': self.creator,
            'producer': self.producer,
            'creation_date': self.creation_date.isoformat() if self.creation_date else None,
            'modification_date': self.modification_date.isoformat() if self.modification_date else None,
            'page_count': self.page_count,
            'file_size': self.file_size,
            'language': self.language,
            'keywords': self.keywords,
            'doi': self.doi,
            'pmid': self.pmid,
            'journal': self.journal,
            'publication_date': self.publication_date,
            'medical_specialty': self.medical_specialty,
            'document_type': self.document_type
        }

@dataclass
class ProcessedDocument:
    """Processed document with text and metadata"""
    id: str
    title: str
    content: str
    metadata: PDFMetadata
    pages: List[Dict[str, Any]]
    processing_time: float
    extraction_method: str
    confidence_score: float
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content[:1000] + "..." if len(self.content) > 1000 else self.content,
            'metadata': self.metadata.to_dict(),
            'page_count': len(self.pages),
            'processing_time': self.processing_time,
            'extraction_method': self.extraction_method,
            'confidence_score': self.confidence_score,
            'content_length': len(self.content)
        }

class PDFTextExtractor:
    """Handles PDF text extraction with multiple methods"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        if not PDF_LIBRARIES_AVAILABLE:
            raise ConfigurationError(
                f"PDF processing libraries not available: {missing_lib}. "
                "Install with: pip install PyPDF2 pdfplumber pdf2image pytesseract PyMuPDF"
            )
        
        # OCR configuration
        self.tesseract_config = '--oem 3 --psm 6 -l eng'
        
        # Performance tracking
        self.extraction_stats = {
            'total_pdfs': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'ocr_required': 0,
            'average_processing_time': 0.0
        }
    
    async def extract_text_from_pdf(
        self, 
        pdf_data: bytes, 
        filename: str = None,
        use_ocr: bool = True,
        extract_images: bool = False
    ) -> ProcessedDocument:
        """Extract text from PDF with multiple fallback methods"""
        start_time = time.time()
        
        try:
            self.logger.info(f"Processing PDF: {filename or 'unknown'}")
            
            # Generate document ID
            doc_id = self._generate_document_id(pdf_data, filename)
            
            # Try multiple extraction methods
            extraction_result = await self._try_extraction_methods(
                pdf_data, use_ocr, extract_images
            )
            
            if not extraction_result:
                raise ProcessingError("All extraction methods failed")
            
            text_content = extraction_result['text']
            pages = extraction_result['pages']
            method = extraction_result['method']
            confidence = extraction_result['confidence']
            
            # Extract metadata
            metadata = await self._extract_pdf_metadata(pdf_data, text_content)
            
            # Enhance metadata with medical information
            metadata = await self._enhance_medical_metadata(metadata, text_content)
            
            # Clean and process text
            cleaned_text = self._clean_extracted_text(text_content)
            
            # Create processed document
            processing_time = time.time() - start_time
            
            processed_doc = ProcessedDocument(
                id=doc_id,
                title=metadata.title or filename or f"Document_{doc_id[:8]}",
                content=cleaned_text,
                metadata=metadata,
                pages=pages,
                processing_time=processing_time,
                extraction_method=method,
                confidence_score=confidence
            )
            
            # Update statistics
            self._update_stats(processing_time, True, method == 'ocr')
            
            self.logger.info(f"Successfully processed PDF {filename}: {len(cleaned_text)} chars in {processing_time:.2f}s")
            return processed_doc
            
        except Exception as e:
            processing_time = time.time() - start_time
            self._update_stats(processing_time, False, False)
            self.logger.error(f"PDF processing failed for {filename}: {e}")
            raise ProcessingError(f"PDF processing failed: {e}")
    
    async def _try_extraction_methods(
        self, 
        pdf_data: bytes, 
        use_ocr: bool, 
        extract_images: bool
    ) -> Optional[Dict[str, Any]]:
        """Try different extraction methods in order of preference"""
        
        methods = [
            ('pdfplumber', self._extract_with_pdfplumber),
            ('pymupdf', self._extract_with_pymupdf),
            ('pypdf2', self._extract_with_pypdf2),
        ]
        
        if use_ocr:
            methods.append(('ocr', self._extract_with_ocr))
        
        for method_name, extraction_func in methods:
            try:
                self.logger.debug(f"Trying extraction method: {method_name}")
                result = await extraction_func(pdf_data, extract_images)
                
                if result and result.get('text', '').strip():
                    # Check text quality
                    text_quality = self._assess_text_quality(result['text'])
                    if text_quality > 0.3:  # Minimum quality threshold
                        result['method'] = method_name
                        result['confidence'] = text_quality
                        self.logger.info(f"Successful extraction with {method_name}")
                        return result
                
            except Exception as e:
                self.logger.debug(f"Extraction method {method_name} failed: {e}")
                continue
        
        return None
    
    async def _extract_with_pdfplumber(
        self, 
        pdf_data: bytes, 
        extract_images: bool
    ) -> Dict[str, Any]:
        """Extract text using pdfplumber"""
        import io
        
        text_parts = []
        pages = []
        
        with pdfplumber.open(io.BytesIO(pdf_data)) as pdf:
            for page_num, page in enumerate(pdf.pages):
                try:
                    # Extract text
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
                        
                        # Extract page metadata
                        page_info = {
                            'page_number': page_num + 1,
                            'text': page_text,
                            'char_count': len(page_text),
                            'tables': len(page.find_tables()) if hasattr(page, 'find_tables') else 0
                        }
                        pages.append(page_info)
                
                except Exception as e:
                    self.logger.debug(f"Failed to extract page {page_num + 1}: {e}")
                    continue
        
        return {
            'text': '\n'.join(text_parts),
            'pages': pages
        }
    
    async def _extract_with_pymupdf(
        self, 
        pdf_data: bytes, 
        extract_images: bool
    ) -> Dict[str, Any]:
        """Extract text using PyMuPDF"""
        doc = fitz.open(stream=pdf_data, filetype="pdf")
        
        text_parts = []
        pages = []
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            
            try:
                # Extract text
                page_text = page.get_text()
                if page_text.strip():
                    text_parts.append(page_text)
                    
                    # Extract page metadata
                    page_info = {
                        'page_number': page_num + 1,
                        'text': page_text,
                        'char_count': len(page_text)
                    }
                    
                    # Extract images if requested
                    if extract_images:
                        image_list = page.get_images()
                        page_info['image_count'] = len(image_list)
                    
                    pages.append(page_info)
            
            except Exception as e:
                self.logger.debug(f"Failed to extract page {page_num + 1} with PyMuPDF: {e}")
                continue
        
        doc.close()
        
        return {
            'text': '\n'.join(text_parts),
            'pages': pages
        }
    
    async def _extract_with_pypdf2(
        self, 
        pdf_data: bytes, 
        extract_images: bool
    ) -> Dict[str, Any]:
        """Extract text using PyPDF2"""
        import io
        
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_data))
        
        text_parts = []
        pages = []
        
        for page_num, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text.strip():
                    text_parts.append(page_text)
                    
                    page_info = {
                        'page_number': page_num + 1,
                        'text': page_text,
                        'char_count': len(page_text)
                    }
                    pages.append(page_info)
            
            except Exception as e:
                self.logger.debug(f"Failed to extract page {page_num + 1} with PyPDF2: {e}")
                continue
        
        return {
            'text': '\n'.join(text_parts),
            'pages': pages
        }
    
    async def _extract_with_ocr(
        self, 
        pdf_data: bytes, 
        extract_images: bool
    ) -> Dict[str, Any]:
        """Extract text using OCR"""
        try:
            # Convert PDF to images
            images = convert_from_bytes(
                pdf_data, 
                dpi=300,  # High DPI for better OCR
                fmt='PNG'
            )
            
            text_parts = []
            pages = []
            
            for page_num, image in enumerate(images):
                try:
                    # Perform OCR
                    page_text = pytesseract.image_to_string(
                        image, 
                        config=self.tesseract_config
                    )
                    
                    if page_text.strip():
                        text_parts.append(page_text)
                        
                        page_info = {
                            'page_number': page_num + 1,
                            'text': page_text,
                            'char_count': len(page_text),
                            'extraction_method': 'ocr'
                        }
                        pages.append(page_info)
                
                except Exception as e:
                    self.logger.debug(f"OCR failed for page {page_num + 1}: {e}")
                    continue
            
            return {
                'text': '\n'.join(text_parts),
                'pages': pages
            }
            
        except Exception as e:
            self.logger.error(f"OCR extraction failed: {e}")
            raise ProcessingError(f"OCR extraction failed: {e}")
    
    def _assess_text_quality(self, text: str) -> float:
        """Assess the quality of extracted text"""
        if not text or len(text.strip()) < 10:
            return 0.0
        
        # Calculate various quality metrics
        char_count = len(text)
        word_count = len(text.split())
        
        if word_count == 0:
            return 0.0
        
        # Check for reasonable word length
        avg_word_length = char_count / word_count
        if avg_word_length < 2 or avg_word_length > 20:
            return 0.1
        
        # Check for proper spacing
        space_ratio = text.count(' ') / char_count
        if space_ratio < 0.1 or space_ratio > 0.3:
            return 0.2
        
        # Check for alphanumeric content
        alpha_ratio = sum(1 for c in text if c.isalpha()) / char_count
        if alpha_ratio < 0.5:
            return 0.3
        
        # Check for medical terms (indicates medical document)
        medical_terms = [
            'patient', 'treatment', 'diagnosis', 'therapy', 'medical', 'clinical',
            'study', 'research', 'disease', 'condition', 'symptoms', 'medication'
        ]
        
        text_lower = text.lower()
        medical_term_count = sum(1 for term in medical_terms if term in text_lower)
        
        # Base quality score
        quality_score = 0.7
        
        # Boost for medical content
        if medical_term_count >= 3:
            quality_score += 0.2
        elif medical_term_count >= 1:
            quality_score += 0.1
        
        return min(1.0, quality_score)
    
    async def _extract_pdf_metadata(
        self, 
        pdf_data: bytes, 
        text_content: str
    ) -> PDFMetadata:
        """Extract metadata from PDF"""
        try:
            import io
            
            # Try with PyPDF2 first
            metadata = {}
            try:
                reader = PyPDF2.PdfReader(io.BytesIO(pdf_data))
                if reader.metadata:
                    metadata = {
                        'title': reader.metadata.get('/Title', ''),
                        'author': reader.metadata.get('/Author', ''),
                        'subject': reader.metadata.get('/Subject', ''),
                        'creator': reader.metadata.get('/Creator', ''),
                        'producer': reader.metadata.get('/Producer', ''),
                        'creation_date': reader.metadata.get('/CreationDate'),
                        'modification_date': reader.metadata.get('/ModDate')
                    }
            except:
                pass
            
            # Try with PyMuPDF as fallback
            if not metadata:
                try:
                    doc = fitz.open(stream=pdf_data, filetype="pdf")
                    metadata = doc.metadata
                    doc.close()
                except:
                    pass
            
            # Parse dates
            creation_date = None
            modification_date = None
            
            try:
                if metadata.get('creation_date'):
                    creation_date = self._parse_pdf_date(metadata['creation_date'])
            except:
                pass
            
            try:
                if metadata.get('modification_date'):
                    modification_date = self._parse_pdf_date(metadata['modification_date'])
            except:
                pass
            
            # Extract additional metadata from text
            text_metadata = self._extract_metadata_from_text(text_content)
            
            return PDFMetadata(
                title=metadata.get('title', '') or text_metadata.get('title', ''),
                authors=self._parse_authors(metadata.get('author', '')) or text_metadata.get('authors', []),
                subject=metadata.get('subject', ''),
                creator=metadata.get('creator', ''),
                producer=metadata.get('producer', ''),
                creation_date=creation_date,
                modification_date=modification_date,
                page_count=len(pdf_data) // 1000,  # Rough estimate
                file_size=len(pdf_data),
                language=text_metadata.get('language', 'en'),
                keywords=text_metadata.get('keywords', []),
                doi=text_metadata.get('doi'),
                pmid=text_metadata.get('pmid'),
                journal=text_metadata.get('journal'),
                publication_date=text_metadata.get('publication_date'),
                medical_specialty=text_metadata.get('medical_specialty'),
                document_type=text_metadata.get('document_type', 'medical_document')
            )
            
        except Exception as e:
            self.logger.error(f"Metadata extraction failed: {e}")
            return PDFMetadata(
                title='', authors=[], subject='', creator='', producer='',
                creation_date=None, modification_date=None, page_count=0,
                file_size=len(pdf_data), language='en', keywords=[], doi=None,
                pmid=None, journal=None, publication_date=None,
                medical_specialty=None, document_type='medical_document'
            )
    
    def _parse_pdf_date(self, date_str: str) -> Optional[datetime]:
        """Parse PDF date string"""
        try:
            # PDF date format: D:YYYYMMDDHHmmSSOHH'mm
            if date_str.startswith("D:"):
                date_str = date_str[2:]
            
            # Extract just the date part
            date_part = date_str[:14]  # YYYYMMDDHHMMSS
            
            if len(date_part) >= 8:
                year = int(date_part[:4])
                month = int(date_part[4:6])
                day = int(date_part[6:8])
                
                hour = int(date_part[8:10]) if len(date_part) >= 10 else 0
                minute = int(date_part[10:12]) if len(date_part) >= 12 else 0
                second = int(date_part[12:14]) if len(date_part) >= 14 else 0
                
                return datetime(year, month, day, hour, minute, second)
        
        except:
            pass
        
        return None
    
    def _parse_authors(self, author_string: str) -> List[str]:
        """Parse author string into list"""
        if not author_string:
            return []
        
        # Split by common delimiters
        authors = re.split(r'[,;]|\band\b', author_string)
        return [author.strip() for author in authors if author.strip()]
    
    def _extract_metadata_from_text(self, text: str) -> Dict[str, Any]:
        """Extract metadata from document text"""
        metadata = {}
        
        # Extract DOI
        doi_match = re.search(r'doi:\s*([^\s]+)', text, re.IGNORECASE)
        if doi_match:
            metadata['doi'] = doi_match.group(1)
        
        # Extract PMID
        pmid_match = re.search(r'pmid:\s*(\d+)', text, re.IGNORECASE)
        if pmid_match:
            metadata['pmid'] = pmid_match.group(1)
        
        # Extract journal name (look for common patterns)
        journal_patterns = [
            r'published in ([^.\n]+)',
            r'journal of ([^.\n]+)',
            r'([^.\n]+) journal',
            r'New England Journal of Medicine',
            r'The Lancet',
            r'Nature Medicine',
            r'JAMA'
        ]
        
        for pattern in journal_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                metadata['journal'] = match.group(1 if 'published in' in pattern else 0).strip()
                break
        
        # Detect medical specialty
        specialty_keywords = {
            'cardiology': ['heart', 'cardiac', 'cardiovascular', 'ecg', 'myocardial'],
            'endocrinology': ['diabetes', 'insulin', 'glucose', 'thyroid', 'hormone'],
            'neurology': ['brain', 'neurological', 'seizure', 'stroke', 'dementia'],
            'oncology': ['cancer', 'tumor', 'chemotherapy', 'oncology', 'malignant'],
            'pulmonology': ['lung', 'respiratory', 'asthma', 'copd', 'pneumonia']
        }
        
        text_lower = text.lower()
        specialty_scores = {}
        
        for specialty, keywords in specialty_keywords.items():
            score = sum(text_lower.count(keyword) for keyword in keywords)
            if score > 0:
                specialty_scores[specialty] = score
        
        if specialty_scores:
            metadata['medical_specialty'] = max(specialty_scores, key=specialty_scores.get)
        
        # Determine document type
        if any(word in text_lower for word in ['abstract', 'introduction', 'methods', 'results', 'conclusion']):
            metadata['document_type'] = 'research_paper'
        elif any(word in text_lower for word in ['guidelines', 'recommendations', 'protocol']):
            metadata['document_type'] = 'clinical_guideline'
        elif any(word in text_lower for word in ['patient', 'history', 'examination', 'assessment']):
            metadata['document_type'] = 'clinical_note'
        else:
            metadata['document_type'] = 'medical_document'
        
        return metadata
    
    async def _enhance_medical_metadata(
        self, 
        metadata: PDFMetadata, 
        text_content: str
    ) -> PDFMetadata:
        """Enhance metadata with additional medical information"""
        try:
            # Extract medical terms and keywords
            medical_keywords = self._extract_medical_keywords(text_content)
            if medical_keywords:
                metadata.keywords.extend(medical_keywords)
            
            # Remove duplicates
            metadata.keywords = list(set(metadata.keywords))
            
            return metadata
            
        except Exception as e:
            self.logger.debug(f"Medical metadata enhancement failed: {e}")
            return metadata
    
    def _extract_medical_keywords(self, text: str) -> List[str]:
        """Extract medical keywords from text"""
        # This is a simplified version - in production you might use medical NER
        common_medical_terms = [
            'diagnosis', 'treatment', 'therapy', 'medication', 'symptoms',
            'disease', 'condition', 'patient', 'clinical', 'medical',
            'healthcare', 'pharmaceutical', 'therapeutic', 'intervention'
        ]
        
        text_lower = text.lower()
        found_keywords = []
        
        for term in common_medical_terms:
            if term in text_lower:
                found_keywords.append(term)
        
        return found_keywords[:10]  # Limit to prevent noise
    
    def _clean_extracted_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page headers/footers (common patterns)
        text = re.sub(r'Page \d+ of \d+', '', text, flags=re.IGNORECASE)
        
        # Remove excessive newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Fix common OCR errors in medical text
        ocr_corrections = {
            r'\bl\b': 'I',  # Common OCR mistake
            r'\b0\b': 'O',  # Zero vs O
            r'rn': 'm',     # Common in medical text
        }
        
        for pattern, replacement in ocr_corrections.items():
            text = re.sub(pattern, replacement, text)
        
        return text.strip()
    
    def _generate_document_id(self, pdf_data: bytes, filename: str = None) -> str:
        """Generate unique document ID"""
        content_hash = hashlib.md5(pdf_data).hexdigest()
        if filename:
            filename_hash = hashlib.md5(filename.encode()).hexdigest()[:8]
            return f"pdf_{filename_hash}_{content_hash[:8]}"
        else:
            return f"pdf_{content_hash[:16]}"
    
    def _update_stats(self, processing_time: float, success: bool, used_ocr: bool):
        """Update processing statistics"""
        self.extraction_stats['total_pdfs'] += 1
        
        if success:
            self.extraction_stats['successful_extractions'] += 1
        else:
            self.extraction_stats['failed_extractions'] += 1
        
        if used_ocr:
            self.extraction_stats['ocr_required'] += 1
        
        # Update average processing time
        total = self.extraction_stats['total_pdfs']
        current_avg = self.extraction_stats['average_processing_time']
        self.extraction_stats['average_processing_time'] = (
            (current_avg * (total - 1) + processing_time) / total
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get extraction statistics"""
        return self.extraction_stats.copy()

# Utility functions
async def process_pdf_file(
    pdf_path: str, 
    use_ocr: bool = True,
    extract_images: bool = False
) -> ProcessedDocument:
    """Process a PDF file from path"""
    extractor = PDFTextExtractor()
    
    with open(pdf_path, 'rb') as f:
        pdf_data = f.read()
    
    filename = Path(pdf_path).name
    return await extractor.extract_text_from_pdf(pdf_data, filename, use_ocr, extract_images)

async def process_pdf_bytes(
    pdf_data: bytes,
    filename: str = None,
    use_ocr: bool = True,
    extract_images: bool = False
) -> ProcessedDocument:
    """Process PDF from bytes"""
    extractor = PDFTextExtractor()
    return await extractor.extract_text_from_pdf(pdf_data, filename, use_ocr, extract_images)

if __name__ == "__main__":
    # Test PDF processor
    async def test_pdf_processor():
        print("Testing PDF Processor...")
        
        if not PDF_LIBRARIES_AVAILABLE:
            print(f"❌ PDF libraries not available: {missing_lib}")
            return
        
        try:
            # Create a simple test (would need actual PDF file)
            extractor = PDFTextExtractor()
            print(f"✓ PDF extractor initialized")
            
            # Get statistics
            stats = extractor.get_stats()
            print(f"✓ Initial stats: {stats}")
            
            print("📋 PDF processor ready for use")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run test
    # asyncio.run(test_pdf_processor())
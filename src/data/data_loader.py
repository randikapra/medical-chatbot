"""
Medical Document Data Loader for Medical Chatbot
Handles loading various document formats and integrating with vector database
"""

import asyncio
import logging
import os
import mimetypes
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass
from datetime import datetime
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor

try:
    import docx
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    docx = None
    DocxDocument = None
    DOCX_AVAILABLE = False

try:
    import openpyxl
    from openpyxl import load_workbook
    EXCEL_AVAILABLE = True
except ImportError:
    openpyxl = None
    load_workbook = None
    EXCEL_AVAILABLE = False

from config import settings
from .pdf_processor import PDFTextExtractor, ProcessedDocument, process_pdf_bytes
from .preprocessor import MedicalTextPreprocessor
from ..vector_db import (
    get_medical_vector_system, store_medical_documents,
    MedicalDocumentEmbedder, get_embedding_generator
)
from ..utils.logger import get_logger
from ..utils.exceptions import ProcessingError, ConfigurationError

logger = get_logger(__name__)

@dataclass
class DocumentFile:
    """Represents a document file to be processed"""
    path: str
    filename: str
    file_type: str
    size: int
    created_at: datetime
    modified_at: datetime
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'path': self.path,
            'filename': self.filename,
            'file_type': self.file_type,
            'size': self.size,
            'created_at': self.created_at.isoformat(),
            'modified_at': self.modified_at.isoformat()
        }

@dataclass
class LoadingResult:
    """Result of document loading operation"""
    success: bool
    documents_processed: int
    documents_failed: int
    total_size: int
    processing_time: float
    errors: List[str]
    successful_files: List[str]
    failed_files: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'success': self.success,
            'documents_processed': self.documents_processed,
            'documents_failed': self.documents_failed,
            'total_size': self.total_size,
            'processing_time': self.processing_time,
            'error_count': len(self.errors),
            'success_rate': self.documents_processed / max(1, self.documents_processed + self.documents_failed)
        }

class DocumentReader:
    """Base class for document readers"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
    
    async def can_read(self, file_path: str) -> bool:
        """Check if this reader can handle the file"""
        raise NotImplementedError
    
    async def read_document(self, file_path: str) -> Dict[str, Any]:
        """Read document and return content with metadata"""
        raise NotImplementedError

class PDFReader(DocumentReader):
    """PDF document reader"""
    
    def __init__(self):
        super().__init__()
        self.pdf_extractor = PDFTextExtractor()
    
    async def can_read(self, file_path: str) -> bool:
        return file_path.lower().endswith('.pdf')
    
    async def read_document(self, file_path: str) -> Dict[str, Any]:
        try:
            with open(file_path, 'rb') as f:
                pdf_data = f.read()
            
            filename = Path(file_path).name
            processed_doc = await process_pdf_bytes(pdf_data, filename)
            
            return {
                'id': processed_doc.id,
                'title': processed_doc.title,
                'content': processed_doc.content,
                'metadata': processed_doc.metadata.to_dict(),
                'processing_info': {
                    'extraction_method': processed_doc.extraction_method,
                    'confidence_score': processed_doc.confidence_score,
                    'processing_time': processed_doc.processing_time
                }
            }
        except Exception as e:
            raise ProcessingError(f"PDF reading failed: {e}")

class TextReader(DocumentReader):
    """Plain text document reader"""
    
    async def can_read(self, file_path: str) -> bool:
        return file_path.lower().endswith(('.txt', '.md', '.rst'))
    
    async def read_document(self, file_path: str) -> Dict[str, Any]:
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'cp1252']
            content = None
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        content = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            
            if content is None:
                raise ProcessingError("Could not decode file with any supported encoding")
            
            filename = Path(file_path).name
            doc_id = f"txt_{hash(content)}_{int(datetime.now().timestamp())}"
            
            # Extract basic metadata
            metadata = {
                'title': filename,
                'filename': filename,
                'file_type': Path(file_path).suffix[1:],
                'file_size': len(content.encode('utf-8')),
                'content_length': len(content),
                'word_count': len(content.split()),
                'document_type': 'text_document'
            }
            
            # Try to extract title from content
            lines = content.split('\n')[:10]  # First 10 lines
            for line in lines:
                line = line.strip()
                if line and len(line) < 200:  # Reasonable title length
                    metadata['title'] = line
                    break
            
            return {
                'id': doc_id,
                'title': metadata['title'],
                'content': content,
                'metadata': metadata,
                'processing_info': {
                    'extraction_method': 'text_reader',
                    'confidence_score': 1.0,
                    'processing_time': 0.01
                }
            }
            
        except Exception as e:
            raise ProcessingError(f"Text reading failed: {e}")

class DocxReader(DocumentReader):
    """DOCX document reader"""
    
    def __init__(self):
        super().__init__()
        if not DOCX_AVAILABLE:
            raise ConfigurationError("python-docx not available. Install with: pip install python-docx")
    
    async def can_read(self, file_path: str) -> bool:
        return file_path.lower().endswith('.docx')
    
    async def read_document(self, file_path: str) -> Dict[str, Any]:
        try:
            doc = DocxDocument(file_path)
            
            # Extract text content
            content_parts = []
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    content_parts.append(paragraph.text)
            
            content = '\n'.join(content_parts)
            
            # Extract metadata
            filename = Path(file_path).name
            doc_id = f"docx_{hash(content)}_{int(datetime.now().timestamp())}"
            
            metadata = {
                'title': doc.core_properties.title or filename,
                'authors': [doc.core_properties.author] if doc.core_properties.author else [],
                'subject': doc.core_properties.subject or '',
                'filename': filename,
                'file_type': 'docx',
                'content_length': len(content),
                'word_count': len(content.split()),
                'paragraph_count': len([p for p in doc.paragraphs if p.text.strip()]),
                'document_type': 'text_document'
            }
            
            # Parse creation and modification dates
            if doc.core_properties.created:
                metadata['creation_date'] = doc.core_properties.created.isoformat()
            if doc.core_properties.modified:
                metadata['modification_date'] = doc.core_properties.modified.isoformat()
            
            return {
                'id': doc_id,
                'title': metadata['title'],
                'content': content,
                'metadata': metadata,
                'processing_info': {
                    'extraction_method': 'docx_reader',
                    'confidence_score': 1.0,
                    'processing_time': 0.05
                }
            }
            
        except Exception as e:
            raise ProcessingError(f"DOCX reading failed: {e}")

class MedicalDataLoader:
    """Main data loader for medical documents"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Initialize readers
        self.readers = []
        
        # Always available readers
        self.readers.extend([
            PDFReader(),
            TextReader()
        ])
        
        # Optional readers
        if DOCX_AVAILABLE:
            self.readers.append(DocxReader())
        
        # Initialize preprocessor
        self.preprocessor = MedicalTextPreprocessor()
        
        # Processing statistics
        self.processing_stats = {
            'total_files_processed': 0,
            'successful_loads': 0,
            'failed_loads': 0,
            'total_processing_time': 0.0,
            'average_processing_time': 0.0,
            'files_by_type': {},
            'errors_by_type': {}
        }
        
        # Thread pool for I/O operations
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    async def load_document_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Load a single document file"""
        start_time = asyncio.get_event_loop().time()
        
        try:
            self.logger.info(f"Loading document: {file_path}")
            
            # Check if file exists
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            
            # Check file size
            file_size = os.path.getsize(file_path)
            if file_size > settings.max_file_size:
                raise ProcessingError(f"File too large: {file_size} bytes (max: {settings.max_file_size})")
            
            # Find appropriate reader
            reader = await self._find_reader(file_path)
            if not reader:
                raise ProcessingError(f"No suitable reader found for file: {file_path}")
            
            # Read document
            document = await reader.read_document(file_path)
            
            # Preprocess content
            if document.get('content'):
                processed_content = await self.preprocessor.preprocess_medical_text(
                    document['content']
                )
                document['content'] = processed_content
                document['metadata']['preprocessed'] = True
            
            # Update statistics
            processing_time = asyncio.get_event_loop().time() - start_time
            self._update_stats(file_path, True, processing_time)
            
            self.logger.info(f"Successfully loaded {file_path} in {processing_time:.2f}s")
            return document
            
        except Exception as e:
            processing_time = asyncio.get_event_loop().time() - start_time
            self._update_stats(file_path, False, processing_time, str(e))
            self.logger.error(f"Failed to load {file_path}: {e}")
            return None
    
    async def load_directory(
        self, 
        directory_path: str,
        recursive: bool = True,
        file_patterns: List[str] = None,
        store_in_vector_db: bool = True
    ) -> LoadingResult:
        """Load all supported documents from a directory"""
        start_time = asyncio.get_event_loop().time()
        
        try:
            self.logger.info(f"Loading documents from directory: {directory_path}")
            
            # Find all files
            files_to_process = await self._find_files(directory_path, recursive, file_patterns)
            
            if not files_to_process:
                self.logger.warning(f"No supported files found in {directory_path}")
                return LoadingResult(
                    success=True, documents_processed=0, documents_failed=0,
                    total_size=0, processing_time=0.0, errors=[], 
                    successful_files=[], failed_files=[]
                )
            
            self.logger.info(f"Found {len(files_to_process)} files to process")
            
            # Process files
            successful_documents = []
            failed_files = []
            errors = []
            total_size = 0
            
            for file_info in files_to_process:
                try:
                    document = await self.load_document_file(file_info.path)
                    if document:
                        successful_documents.append(document)
                        total_size += file_info.size
                    else:
                        failed_files.append(file_info.path)
                        errors.append(f"Failed to load {file_info.filename}")
                        
                except Exception as e:
                    failed_files.append(file_info.path)
                    errors.append(f"Error loading {file_info.filename}: {str(e)}")
            
            # Store in vector database if requested
            if store_in_vector_db and successful_documents:
                try:
                    self.logger.info(f"Storing {len(successful_documents)} documents in vector database")
                    
                    # Determine document type based on file types
                    document_type = self._determine_document_type(files_to_process)
                    
                    storage_success = await store_medical_documents(
                        successful_documents, document_type
                    )
                    
                    if not storage_success:
                        self.logger.warning("Failed to store some documents in vector database")
                    
                except Exception as e:
                    self.logger.error(f"Vector database storage failed: {e}")
                    errors.append(f"Vector storage failed: {str(e)}")
            
            processing_time = asyncio.get_event_loop().time() - start_time
            
            result = LoadingResult(
                success=len(successful_documents) > 0,
                documents_processed=len(successful_documents),
                documents_failed=len(failed_files),
                total_size=total_size,
                processing_time=processing_time,
                errors=errors,
                successful_files=[doc['metadata']['filename'] for doc in successful_documents],
                failed_files=[Path(f).name for f in failed_files]
            )
            
            self.logger.info(
                f"Directory loading completed: {result.documents_processed} successful, "
                f"{result.documents_failed} failed in {processing_time:.2f}s"
            )
            
            return result
            
        except Exception as e:
            processing_time = asyncio.get_event_loop().time() - start_time
            self.logger.error(f"Directory loading failed: {e}")
            
            return LoadingResult(
                success=False, documents_processed=0, documents_failed=0,
                total_size=0, processing_time=processing_time,
                errors=[str(e)], successful_files=[], failed_files=[]
            )
    
    async def load_document_batch(
        self,
        documents: List[Dict[str, Any]],
        document_type: str = "medical_document",
        store_in_vector_db: bool = True
    ) -> LoadingResult:
        """Load a batch of documents from dictionaries"""
        start_time = asyncio.get_event_loop().time()
        
        try:
            self.logger.info(f"Loading batch of {len(documents)} documents")
            
            successful_documents = []
            failed_documents = []
            errors = []
            total_size = 0
            
            for i, doc_data in enumerate(documents):
                try:
                    # Validate required fields
                    if 'content' not in doc_data:
                        raise ValueError("Document must have 'content' field")
                    
                    # Create document structure
                    doc_id = doc_data.get('id', f"batch_doc_{i}_{int(datetime.now().timestamp())}")
                    title = doc_data.get('title', f"Document {i+1}")
                    content = doc_data['content']
                    
                    # Preprocess content
                    processed_content = await self.preprocessor.preprocess_medical_text(content)
                    
                    # Create metadata
                    metadata = {
                        'title': title,
                        'document_type': document_type,
                        'content_length': len(processed_content),
                        'word_count': len(processed_content.split()),
                        'batch_processed': True,
                        'processing_date': datetime.now().isoformat(),
                        **{k: v for k, v in doc_data.items() if k not in ['id', 'title', 'content']}
                    }
                    
                    document = {
                        'id': doc_id,
                        'title': title,
                        'content': processed_content,
                        'metadata': metadata
                    }
                    
                    successful_documents.append(document)
                    total_size += len(content.encode('utf-8'))
                    
                except Exception as e:
                    failed_documents.append(i)
                    errors.append(f"Document {i}: {str(e)}")
            
            # Store in vector database if requested
            if store_in_vector_db and successful_documents:
                try:
                    storage_success = await store_medical_documents(
                        successful_documents, document_type
                    )
                    
                    if not storage_success:
                        self.logger.warning("Failed to store some documents in vector database")
                    
                except Exception as e:
                    self.logger.error(f"Vector database storage failed: {e}")
                    errors.append(f"Vector storage failed: {str(e)}")
            
            processing_time = asyncio.get_event_loop().time() - start_time
            
            result = LoadingResult(
                success=len(successful_documents) > 0,
                documents_processed=len(successful_documents),
                documents_failed=len(failed_documents),
                total_size=total_size,
                processing_time=processing_time,
                errors=errors,
                successful_files=[doc['title'] for doc in successful_documents],
                failed_files=[f"Document {i}" for i in failed_documents]
            )
            
            self.logger.info(
                f"Batch loading completed: {result.documents_processed} successful, "
                f"{result.documents_failed} failed in {processing_time:.2f}s"
            )
            
            return result
            
        except Exception as e:
            processing_time = asyncio.get_event_loop().time() - start_time
            self.logger.error(f"Batch loading failed: {e}")
            
            return LoadingResult(
                success=False, documents_processed=0, documents_failed=0,
                total_size=0, processing_time=processing_time,
                errors=[str(e)], successful_files=[], failed_files=[]
            )
    
    async def _find_reader(self, file_path: str) -> Optional[DocumentReader]:
        """Find appropriate reader for file"""
        for reader in self.readers:
            if await reader.can_read(file_path):
                return reader
        return None
    
    async def _find_files(
        self, 
        directory_path: str, 
        recursive: bool, 
        file_patterns: List[str] = None
    ) -> List[DocumentFile]:
        """Find all supported files in directory"""
        files = []
        
        # Default supported extensions
        supported_extensions = {'.pdf', '.txt', '.md', '.rst'}
        if DOCX_AVAILABLE:
            supported_extensions.add('.docx')
        
        # Add custom patterns if provided
        if file_patterns:
            for pattern in file_patterns:
                if pattern.startswith('.'):
                    supported_extensions.add(pattern.lower())
        
        try:
            path_obj = Path(directory_path)
            
            if recursive:
                pattern = '**/*'
            else:
                pattern = '*'
            
            for file_path in path_obj.glob(pattern):
                if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                    try:
                        stat = file_path.stat()
                        
                        # Skip files that are too large
                        if stat.st_size > settings.max_file_size:
                            self.logger.warning(f"Skipping large file: {file_path} ({stat.st_size} bytes)")
                            continue
                        
                        files.append(DocumentFile(
                            path=str(file_path),
                            filename=file_path.name,
                            file_type=file_path.suffix[1:].lower(),
                            size=stat.st_size,
                            created_at=datetime.fromtimestamp(stat.st_ctime),
                            modified_at=datetime.fromtimestamp(stat.st_mtime)
                        ))
                        
                    except Exception as e:
                        self.logger.warning(f"Error accessing file {file_path}: {e}")
                        continue
        
        except Exception as e:
            self.logger.error(f"Error scanning directory {directory_path}: {e}")
        
        return files
    
    def _determine_document_type(self, files: List[DocumentFile]) -> str:
        """Determine document type based on files being processed"""
        # Simple heuristic based on file types and names
        file_types = {f.file_type for f in files}
        
        # Check for research papers (PDFs with academic-like names)
        if 'pdf' in file_types:
            academic_indicators = ['journal', 'paper', 'study', 'research', 'pmid', 'doi']
            academic_count = sum(1 for f in files if any(indicator in f.filename.lower() for indicator in academic_indicators))
            
            if academic_count > len(files) * 0.5:
                return 'research_paper'
        
        # Check for clinical guidelines
        guideline_indicators = ['guideline', 'protocol', 'recommendation', 'standard']
        guideline_count = sum(1 for f in files if any(indicator in f.filename.lower() for indicator in guideline_indicators))
        
        if guideline_count > len(files) * 0.3:
            return 'clinical_guideline'
        
        # Default to general medical document
        return 'medical_document'
    
    def _update_stats(self, file_path: str, success: bool, processing_time: float, error: str = None):
        """Update processing statistics"""
        self.processing_stats['total_files_processed'] += 1
        
        if success:
            self.processing_stats['successful_loads'] += 1
        else:
            self.processing_stats['failed_loads'] += 1
        
        self.processing_stats['total_processing_time'] += processing_time
        
        # Update average
        total = self.processing_stats['total_files_processed']
        self.processing_stats['average_processing_time'] = (
            self.processing_stats['total_processing_time'] / total
        )
        
        # Track by file type
        file_ext = Path(file_path).suffix[1:].lower()
        if file_ext not in self.processing_stats['files_by_type']:
            self.processing_stats['files_by_type'][file_ext] = 0
        self.processing_stats['files_by_type'][file_ext] += 1
        
        # Track errors by type
        if error:
            error_type = type(error).__name__ if isinstance(error, Exception) else 'ProcessingError'
            if error_type not in self.processing_stats['errors_by_type']:
                self.processing_stats['errors_by_type'][error_type] = 0
            self.processing_stats['errors_by_type'][error_type] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return self.processing_stats.copy()
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check"""
        try:
            health_status = {
                'status': 'healthy',
                'available_readers': len(self.readers),
                'supported_formats': [],
                'optional_libraries': {}
            }
            
            # Check readers
            for reader in self.readers:
                reader_name = reader.__class__.__name__
                if 'PDF' in reader_name:
                    health_status['supported_formats'].append('pdf')
                elif 'Text' in reader_name:
                    health_status['supported_formats'].extend(['txt', 'md', 'rst'])
                elif 'Docx' in reader_name:
                    health_status['supported_formats'].append('docx')
            
            # Check optional libraries
            health_status['optional_libraries']['docx'] = DOCX_AVAILABLE
            health_status['optional_libraries']['excel'] = EXCEL_AVAILABLE
            
            health_status['statistics'] = self.get_stats()
            
            return health_status
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e)
            }

# Global data loader instance
_data_loader = None

async def get_data_loader() -> MedicalDataLoader:
    """Get or create global data loader instance"""
    global _data_loader
    if _data_loader is None:
        _data_loader = MedicalDataLoader()
    return _data_loader

# Utility functions for easy use
async def load_medical_documents_from_directory(
    directory_path: str,
    document_type: str = "medical_document",
    recursive: bool = True,
    store_in_vector_db: bool = True
) -> LoadingResult:
    """High-level function to load documents from directory"""
    loader = await get_data_loader()
    return await loader.load_directory(
        directory_path, recursive, None, store_in_vector_db
    )

async def load_medical_document_file(
    file_path: str,
    store_in_vector_db: bool = True
) -> bool:
    """High-level function to load a single document"""
    try:
        loader = await get_data_loader()
        document = await loader.load_document_file(file_path)
        
        if document and store_in_vector_db:
            success = await store_medical_documents([document])
            return success
        
        return document is not None
        
    except Exception as e:
        logger.error(f"Failed to load document {file_path}: {e}")
        return False

if __name__ == "__main__":
    # Test data loader
    async def test_data_loader():
        print("Testing Medical Data Loader...")
        
        try:
            loader = MedicalDataLoader()
            
            # Test health check
            health = await loader.health_check()
            print(f"✓ Health check: {health['status']}")
            print(f"✓ Supported formats: {health['supported_formats']}")
            
            # Test batch loading
            test_documents = [
                {
                    'id': 'test_doc_1',
                    'title': 'Diabetes Management',
                    'content': 'Type 2 diabetes mellitus is a chronic condition affecting glucose metabolism...',
                    'authors': ['Dr. Smith'],
                    'specialty': 'endocrinology'
                },
                {
                    'id': 'test_doc_2',
                    'title': 'Hypertension Guidelines',
                    'content': 'Hypertension is defined as blood pressure consistently above 140/90 mmHg...',
                    'authors': ['Dr. Johnson'],
                    'specialty': 'cardiology'
                }
            ]
            
            result = await loader.load_document_batch(
                test_documents, 
                document_type='clinical_guideline',
                store_in_vector_db=False  # Skip vector storage in test
            )
            
            print(f"✓ Batch loading: {result.documents_processed} successful, {result.documents_failed} failed")
            
            # Get statistics
            stats = loader.get_stats()
            print(f"✓ Statistics: {stats['total_files_processed']} files processed")
            
            print("🎉 Data loader test completed successfully!")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run test
    # asyncio.run(test_data_loader())
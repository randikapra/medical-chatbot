"""
Data Processing module for Medical Chatbot
Handles PDF processing, document loading, text preprocessing, and data ingestion
"""

from .pdf_processor import (
    PDFTextExtractor,
    PDFMetadata,
    ProcessedDocument,
    process_pdf_file,
    process_pdf_bytes
)

from .data_loader import (
    MedicalDataLoader,
    DocumentFile,
    LoadingResult,
    DocumentReader,
    PDFReader,
    TextReader,
    DocxReader,
    get_data_loader,
    load_medical_documents_from_directory,
    load_medical_document_file
)

from .preprocessor import (
    MedicalTextPreprocessor,
    preprocess_medical_text,
    extract_medical_entities,
    validate_medical_text
)

from .embeddings import (
    EmbeddingGenerator,
    EmbeddingModel,
    MedicalDocumentEmbedder,
    get_embedding_generator,
    embed_text,
    embed_texts_batch,
    embed_medical_document
)

from ..utils.logger import get_logger
from ..utils.exceptions import ProcessingError

import asyncio
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

logger = get_logger(__name__)

class MedicalDataProcessingPipeline:
    """Complete data processing pipeline for medical documents"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.data_loader = None
        self.preprocessor = None
        self.embedding_generator = None
        self.initialized = False
        
        # Processing statistics
        self.pipeline_stats = {
            'total_documents_processed': 0,
            'successful_documents': 0,
            'failed_documents': 0,
            'total_processing_time': 0.0,
            'documents_by_type': {},
            'processing_stages': {
                'loading': 0,
                'preprocessing': 0,
                'embedding': 0,
                'storage': 0
            }
        }
    
    async def initialize(self):
        """Initialize the complete data processing pipeline"""
        try:
            if self.initialized:
                return
            
            self.logger.info("Initializing Medical Data Processing Pipeline...")
            
            # Initialize components
            self.data_loader = await get_data_loader()
            self.preprocessor = MedicalTextPreprocessor()
            self.embedding_generator = await get_embedding_generator()
            
            self.initialized = True
            self.logger.info("Medical Data Processing Pipeline initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize data processing pipeline: {e}")
            raise ProcessingError(f"Pipeline initialization failed: {e}")
    
    async def process_document_directory(
        self,
        directory_path: str,
        document_type: str = "medical_document",
        recursive: bool = True,
        store_in_vector_db: bool = True,
        preprocessing_options: Dict[str, bool] = None
    ) -> Dict[str, Any]:
        """Process all documents in a directory through the complete pipeline"""
        try:
            if not self.initialized:
                await self.initialize()
            
            self.logger.info(f"Processing documents from directory: {directory_path}")
            
            # Set default preprocessing options
            if preprocessing_options is None:
                preprocessing_options = {
                    'preserve_structure': True,
                    'expand_abbreviations': True,
                    'normalize_units': True,
                    'clean_text': True
                }
            
            # Step 1: Load documents
            loading_result = await self.data_loader.load_directory(
                directory_path=directory_path,
                recursive=recursive,
                store_in_vector_db=False  # We'll handle storage ourselves
            )
            
            if not loading_result.success:
                return {
                    'success': False,
                    'error': 'Document loading failed',
                    'details': loading_result.to_dict()
                }
            
            # Step 2: Advanced processing pipeline
            processed_documents = []
            processing_errors = []
            
            # Get loaded documents (we need to reload them since we skipped storage)
            documents_to_process = []
            for file_path in [Path(directory_path) / f for f in loading_result.successful_files]:
                try:
                    doc = await self.data_loader.load_document_file(str(file_path))
                    if doc:
                        documents_to_process.append(doc)
                except Exception as e:
                    processing_errors.append(f"Failed to reload {file_path}: {e}")
            
            # Process each document through the pipeline
            for doc in documents_to_process:
                try:
                    processed_doc = await self._process_single_document(
                        doc, document_type, preprocessing_options
                    )
                    if processed_doc:
                        processed_documents.append(processed_doc)
                        
                except Exception as e:
                    processing_errors.append(f"Failed to process {doc.get('title', 'unknown')}: {e}")
            
            # Step 3: Store in vector database
            storage_success = False
            if store_in_vector_db and processed_documents:
                try:
                    from ..vector_db import store_medical_documents
                    storage_success = await store_medical_documents(
                        processed_documents, document_type
                    )
                    
                    if storage_success:
                        self.logger.info(f"Stored {len(processed_documents)} documents in vector database")
                    else:
                        processing_errors.append("Failed to store documents in vector database")
                        
                except Exception as e:
                    processing_errors.append(f"Vector storage error: {e}")
            
            # Update statistics
            self._update_pipeline_stats(len(processed_documents), len(processing_errors))
            
            return {
                'success': len(processed_documents) > 0,
                'documents_processed': len(processed_documents),
                'documents_failed': len(processing_errors),
                'total_documents': loading_result.documents_processed,
                'storage_success': storage_success,
                'errors': processing_errors,
                'processing_time': loading_result.processing_time,
                'document_type': document_type
            }
            
        except Exception as e:
            self.logger.error(f"Document directory processing failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'documents_processed': 0,
                'documents_failed': 0
            }
    
    async def process_single_file(
        self,
        file_path: str,
        document_type: str = "medical_document",
        store_in_vector_db: bool = True,
        preprocessing_options: Dict[str, bool] = None
    ) -> Dict[str, Any]:
        """Process a single file through the complete pipeline"""
        try:
            if not self.initialized:
                await self.initialize()
            
            self.logger.info(f"Processing single file: {file_path}")
            
            # Load document
            document = await self.data_loader.load_document_file(file_path)
            if not document:
                return {
                    'success': False,
                    'error': 'Failed to load document',
                    'file_path': file_path
                }
            
            # Set default preprocessing options
            if preprocessing_options is None:
                preprocessing_options = {
                    'preserve_structure': True,
                    'expand_abbreviations': True,
                    'normalize_units': True,
                    'clean_text': True
                }
            
            # Process through pipeline
            processed_doc = await self._process_single_document(
                document, document_type, preprocessing_options
            )
            
            if not processed_doc:
                return {
                    'success': False,
                    'error': 'Document processing failed',
                    'file_path': file_path
                }
            
            # Store in vector database
            storage_success = False
            if store_in_vector_db:
                try:
                    from ..vector_db import store_medical_documents
                    storage_success = await store_medical_documents([processed_doc], document_type)
                except Exception as e:
                    self.logger.error(f"Vector storage failed: {e}")
            
            return {
                'success': True,
                'document': {
                    'id': processed_doc['id'],
                    'title': processed_doc['title'],
                    'content_length': len(processed_doc['content']),
                    'metadata': processed_doc['metadata']
                },
                'storage_success': storage_success,
                'file_path': file_path,
                'document_type': document_type
            }
            
        except Exception as e:
            self.logger.error(f"Single file processing failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'file_path': file_path
            }
    
    async def _process_single_document(
        self,
        document: Dict[str, Any],
        document_type: str,
        preprocessing_options: Dict[str, bool]
    ) -> Optional[Dict[str, Any]]:
        """Process a single document through the complete pipeline"""
        try:
            # Step 1: Advanced preprocessing
            processed_content = await self.preprocessor.preprocess_medical_text(
                document['content'],
                **preprocessing_options
            )
            
            # Step 2: Extract medical entities
            entities = await self.preprocessor.extract_medical_entities(processed_content)
            
            # Step 3: Validate text quality
            validation = await self.preprocessor.validate_medical_text(processed_content)
            
            if not validation['is_valid']:
                self.logger.warning(f"Document {document.get('id')} failed validation: {validation['issues']}")
                return None
            
            # Step 4: Segment by medical sections
            sections = await self.preprocessor.segment_by_medical_sections(processed_content)
            
            # Step 5: Enhance metadata
            enhanced_metadata = document.get('metadata', {}).copy()
            enhanced_metadata.update({
                'document_type': document_type,
                'processing_pipeline_version': '1.0',
                'processing_date': asyncio.get_event_loop().time(),
                'preprocessing_applied': preprocessing_options,
                'extracted_entities': entities,
                'validation_score': validation['quality_score'],
                'validation_statistics': validation['statistics'],
                'medical_sections': list(sections.keys()),
                'section_count': len(sections)
            })
            
            # Create processed document
            processed_document = {
                'id': document['id'],
                'title': document['title'],
                'content': processed_content,
                'metadata': enhanced_metadata,
                'sections': sections,
                'entities': entities,
                'validation': validation
            }
            
            return processed_document
            
        except Exception as e:
            self.logger.error(f"Document processing failed: {e}")
            return None
    
    def _update_pipeline_stats(self, successful: int, failed: int):
        """Update pipeline statistics"""
        self.pipeline_stats['total_documents_processed'] += successful + failed
        self.pipeline_stats['successful_documents'] += successful
        self.pipeline_stats['failed_documents'] += failed
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline processing statistics"""
        return self.pipeline_stats.copy()
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check on the processing pipeline"""
        try:
            health_status = {
                'status': 'healthy',
                'initialized': self.initialized,
                'components': {}
            }
            
            failed_components = []
            
            # Check data loader
            if self.data_loader:
                loader_health = await self.data_loader.health_check()
                health_status['components']['data_loader'] = loader_health['status']
                if loader_health['status'] != 'healthy':
                    failed_components.append('data_loader')
            else:
                health_status['components']['data_loader'] = 'not_initialized'
                failed_components.append('data_loader')
            
            # Check embedding generator
            if self.embedding_generator:
                embed_health = await self.embedding_generator.health_check()
                health_status['components']['embedding_generator'] = embed_health['status']
                if embed_health['status'] != 'healthy':
                    failed_components.append('embedding_generator')
            else:
                health_status['components']['embedding_generator'] = 'not_initialized'
                failed_components.append('embedding_generator')
            
            # Preprocessor is always healthy if initialized
            health_status['components']['preprocessor'] = 'healthy' if self.preprocessor else 'not_initialized'
            
            # Overall status
            if failed_components:
                health_status['status'] = 'degraded' if len(failed_components) < 3 else 'unhealthy'
                health_status['failed_components'] = failed_components
            
            health_status['statistics'] = self.get_pipeline_stats()
            
            return health_status
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'initialized': self.initialized
            }
    
    async def close(self):
        """Close pipeline and cleanup resources"""
        try:
            if self.embedding_generator:
                await self.embedding_generator.close()
            
            self.initialized = False
            self.logger.info("Medical Data Processing Pipeline closed")
            
        except Exception as e:
            self.logger.error(f"Error closing pipeline: {e}")

# Global pipeline instance
_data_pipeline = None

async def get_data_processing_pipeline() -> MedicalDataProcessingPipeline:
    """Get or create the global data processing pipeline"""
    global _data_pipeline
    if _data_pipeline is None:
        _data_pipeline = MedicalDataProcessingPipeline()
        await _data_pipeline.initialize()
    return _data_pipeline

# High-level utility functions for easy integration
async def process_medical_documents_directory(
    directory_path: str,
    document_type: str = "medical_document",
    recursive: bool = True,
    store_in_vector_db: bool = True
) -> Dict[str, Any]:
    """Process all medical documents in a directory"""
    pipeline = await get_data_processing_pipeline()
    return await pipeline.process_document_directory(
        directory_path, document_type, recursive, store_in_vector_db
    )

async def process_medical_document_file(
    file_path: str,
    document_type: str = "medical_document",
    store_in_vector_db: bool = True
) -> Dict[str, Any]:
    """Process a single medical document file"""
    pipeline = await get_data_processing_pipeline()
    return await pipeline.process_single_file(
        file_path, document_type, store_in_vector_db
    )

async def batch_process_medical_texts(
    texts: List[Dict[str, Any]],
    document_type: str = "medical_document",
    store_in_vector_db: bool = True
) -> Dict[str, Any]:
    """Process a batch of medical texts"""
    try:
        pipeline = await get_data_processing_pipeline()
        
        # Use the data loader's batch processing
        result = await pipeline.data_loader.load_document_batch(
            texts, document_type, store_in_vector_db
        )
        
        return result.to_dict()
        
    except Exception as e:
        logger.error(f"Batch processing failed: {e}")
        return {
            'success': False,
            'error': str(e),
            'documents_processed': 0,
            'documents_failed': len(texts)
        }

async def get_processing_pipeline_health() -> Dict[str, Any]:
    """Get health status of the processing pipeline"""
    try:
        pipeline = await get_data_processing_pipeline()
        return await pipeline.health_check()
    except Exception as e:
        return {
            'status': 'unhealthy',
            'error': str(e)
        }

async def close_processing_pipeline():
    """Close the processing pipeline"""
    global _data_pipeline
    if _data_pipeline:
        await _data_pipeline.close()
        _data_pipeline = None

# Batch processing utilities
async def process_pdf_batch(
    pdf_files: List[str],
    document_type: str = "research_paper",
    store_in_vector_db: bool = True
) -> Dict[str, Any]:
    """Process multiple PDF files"""
    results = {
        'successful': [],
        'failed': [],
        'total_processed': 0,
        'total_failed': 0,
        'errors': []
    }
    
    for pdf_file in pdf_files:
        try:
            result = await process_medical_document_file(
                pdf_file, document_type, store_in_vector_db
            )
            
            if result['success']:
                results['successful'].append(pdf_file)
                results['total_processed'] += 1
            else:
                results['failed'].append(pdf_file)
                results['total_failed'] += 1
                results['errors'].append(f"{pdf_file}: {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            results['failed'].append(pdf_file)
            results['total_failed'] += 1
            results['errors'].append(f"{pdf_file}: {str(e)}")
    
    results['success'] = results['total_processed'] > 0
    return results

# Export main classes and functions
__all__ = [
    # Core classes
    'PDFTextExtractor',
    'PDFMetadata', 
    'ProcessedDocument',
    'MedicalDataLoader',
    'DocumentFile',
    'LoadingResult',
    'DocumentReader',
    'PDFReader',
    'TextReader', 
    'DocxReader',
    'MedicalTextPreprocessor',
    'EmbeddingGenerator',
    'EmbeddingModel',
    'MedicalDocumentEmbedder',
    'MedicalDataProcessingPipeline',
    
    # Factory functions
    'get_data_loader',
    'get_embedding_generator',
    'get_data_processing_pipeline',
    
    # High-level processing functions
    'process_medical_documents_directory',
    'process_medical_document_file',
    'batch_process_medical_texts',
    'process_pdf_batch',
    
    # Utility functions
    'process_pdf_file',
    'process_pdf_bytes', 
    'load_medical_documents_from_directory',
    'load_medical_document_file',
    'preprocess_medical_text',
    'extract_medical_entities',
    'validate_medical_text',
    'embed_text',
    'embed_texts_batch',
    'embed_medical_document',
    
    # Health and management
    'get_processing_pipeline_health',
    'close_processing_pipeline',
    
    # Exceptions
    'ProcessingError'
]

if __name__ == "__main__":
    # Test the complete data processing pipeline
    async def test_data_processing_pipeline():
        print("Testing Medical Data Processing Pipeline...")
        
        try:
            # Initialize pipeline
            pipeline = await get_data_processing_pipeline()
            print("✓ Pipeline initialized")
            
            # Test health check
            health = await pipeline.health_check()
            print(f"✓ Health check: {health['status']}")
            
            # Test text batch processing
            test_texts = [
                {
                    'id': 'test_1',
                    'title': 'Diabetes Management Protocol',
                    'content': '''
                    Chief Complaint: 55-year-old male with poorly controlled Type 2 DM
                    
                    History of Present Illness:
                    Patient reports polyuria, polydipsia, and weight loss over past 3 months. 
                    HbA1c elevated at 10.2%. Currently on metformin 1000mg BID.
                    
                    Physical Examination:
                    BP: 145/90 mmHg, HR: 88 bpm, BMI: 32 kg/m²
                    No acute distress, mild dehydration
                    
                    Assessment and Plan:
                    1. Uncontrolled Type 2 DM - increase metformin to 1000mg TID
                    2. Consider adding insulin glargine 10 units qHS
                    3. Follow-up in 2 weeks for medication adjustment
                    4. Referral to endocrinologist
                    ''',
                    'authors': ['Dr. Smith'],
                    'specialty': 'endocrinology'
                },
                {
                    'id': 'test_2', 
                    'title': 'Hypertension Treatment Guidelines',
                    'content': '''
                    Hypertension Management Protocol
                    
                    Definition: BP consistently ≥ 130/80 mmHg
                    
                    First-line treatments:
                    - ACE inhibitors (lisinopril 10-40mg daily)
                    - ARBs (losartan 50-100mg daily)  
                    - Thiazide diuretics (HCTZ 25-50mg daily)
                    - CCBs (amlodipine 5-10mg daily)
                    
                    Target BP: < 130/80 mmHg for most patients
                    
                    Monitoring: Check BP every 2-4 weeks until controlled
                    ''',
                    'authors': ['Dr. Johnson'],
                    'specialty': 'cardiology'
                }
            ]
            
            batch_result = await batch_process_medical_texts(
                test_texts, 
                document_type='clinical_guideline',
                store_in_vector_db=False  # Skip storage in test
            )
            
            print(f"✓ Batch processing: {batch_result['documents_processed']} successful")
            
            # Test preprocessing
            test_content = "Pt is a 65 y/o F w/ HTN, DM, and CAD. CC: CP and SOB. PE: BP 160/95, HR 110 bpm"
            processed = await preprocess_medical_text(test_content)
            print(f"✓ Preprocessing: {len(test_content)} -> {len(processed)} characters")
            
            # Test entity extraction
            entities = await extract_medical_entities(processed)
            print(f"✓ Entity extraction: {sum(len(items) for items in entities.values())} entities found")
            
            # Test validation
            validation = await validate_medical_text(processed)
            print(f"✓ Validation: {'VALID' if validation['is_valid'] else 'INVALID'} (score: {validation['quality_score']:.2f})")
            
            # Get pipeline statistics
            stats = pipeline.get_pipeline_stats()
            print(f"✓ Pipeline stats: {stats['total_documents_processed']} total processed")
            
            await pipeline.close()
            print("✓ Pipeline closed successfully")
            print("\n🎉 All pipeline tests passed!")
            
        except Exception as e:
            print(f"❌ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Run comprehensive test
    # asyncio.run(test_data_processing_pipeline())
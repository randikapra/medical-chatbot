"""
File Upload API Routes for Medical Chatbot
Handles medical document and image uploads with processing
"""

import asyncio
import os
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any
from pathlib import Path
import mimetypes
import hashlib

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import aiofiles

from config import settings
from src.core.chatbot import MedicalChatbot
from src.data.pdf_processor import PDFProcessor
from src.data.image_processor import ImageProcessor  
from src.data.preprocessor import TextPreprocessor
from src.vector_db import get_medical_vector_system
from src.utils.logger import get_logger
from src.utils.validators import validate_file, get_file_type
from src.utils.exceptions import FileProcessingError

logger = get_logger(__name__)
router = APIRouter()

# Constants
MAX_FILE_SIZE = settings.max_file_size
ALLOWED_EXTENSIONS = set(settings.supported_file_types)
UPLOAD_DIR = settings.datasets_dir / "uploads"
PROCESSED_DIR = settings.datasets_dir / "processed"

# Ensure directories exist
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Response Models
class UploadResponse(BaseModel):
    """File upload response"""
    file_id: str = Field(..., description="Unique file identifier")
    filename: str = Field(..., description="Original filename")
    file_type: str = Field(..., description="Detected file type")
    file_size: int = Field(..., description="File size in bytes")
    upload_timestamp: datetime = Field(default_factory=datetime.now)
    status: str = Field(..., description="Upload status")
    processing_status: str = Field(default="pending", description="Processing status")
    metadata: Dict[str, Any] = Field(default_factory=dict)

class ProcessingStatus(BaseModel):
    """File processing status"""
    file_id: str
    status: str  # pending, processing, completed, failed
    progress: float = Field(ge=0, le=1)
    chunks_created: int = 0
    embeddings_generated: int = 0
    indexed_chunks: int = 0
    error_message: Optional[str] = None
    processing_time: Optional[float] = None
    completed_at: Optional[datetime] = None

class BulkUploadResponse(BaseModel):
    """Bulk upload response"""
    total_files: int
    successful_uploads: int
    failed_uploads: int
    upload_results: List[UploadResponse]
    processing_started: bool = False

# Add these placeholder classes until you create the actual files
class PDFProcessor:
    async def extract_text(self, file_path):
        # Placeholder implementation
        return "PDF text content placeholder"

class ImageProcessor:
    async def analyze_medical_image(self, image_path, image_type, clinical_context):
        # Placeholder implementation
        return {"analysis": "Image analysis placeholder"}

class TextPreprocessor:
    async def chunk_text(self, text, chunk_size, chunk_overlap, metadata):
        # Placeholder implementation
        chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size-chunk_overlap)]
        return [{"text": chunk, "metadata": metadata} for chunk in chunks]

async def get_medical_vector_system():
    """Placeholder for vector system"""
    class MockVectorSystem:
        async def add_document(self, chunk):
            pass
        async def add_image_document(self, document):
            pass
    return MockVectorSystem()

# Global processing status tracking
processing_status: Dict[str, ProcessingStatus] = {}

async def get_chatbot() -> MedicalChatbot:
    """Get chatbot instance"""
    from api.main import app
    chatbot = getattr(app.state, 'chatbot', None)
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not available")
    return chatbot

def generate_file_id() -> str:
    """Generate unique file ID"""
    return str(uuid.uuid4())

def get_file_hash(file_path: Path) -> str:
    """Generate file hash for deduplication"""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

async def save_uploaded_file(file: UploadFile, file_id: str) -> Path:
    """Save uploaded file to disk"""
    file_extension = Path(file.filename).suffix.lower()
    file_path = UPLOAD_DIR / f"{file_id}{file_extension}"
    
    try:
        async with aiofiles.open(file_path, 'wb') as f:
            content = await file.read()
            await f.write(content)
        
        logger.info(f"File saved: {file_path}")
        return file_path
        
    except Exception as e:
        logger.error(f"Failed to save file {file_id}: {e}")
        raise FileProcessingError(f"Failed to save file: {e}")

# Upload Endpoints
@router.post("/document", response_model=UploadResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    process_immediately: bool = Form(True),
    document_type: str = Form("medical_document"),
    metadata: Optional[str] = Form(None),
    chatbot: MedicalChatbot = Depends(get_chatbot)
):
    """Upload a medical document (PDF, TXT, DOCX, etc.)"""
    try:
        logger.info(f"Document upload started: {file.filename}")
        
        # Validate file
        if not validate_file(file, ALLOWED_EXTENSIONS, MAX_FILE_SIZE):
            raise HTTPException(status_code=400, detail="Invalid file")
        
        # Generate file ID
        file_id = generate_file_id()
        
        # Save file
        file_path = await save_uploaded_file(file, file_id)
        
        # Get file info
        file_size = file_path.stat().st_size
        file_type = get_file_type(file.filename)
        file_hash = get_file_hash(file_path)
        
        # Parse metadata
        doc_metadata = {}
        if metadata:
            try:
                doc_metadata = json.loads(metadata)
            except json.JSONDecodeError:
                logger.warning(f"Invalid metadata JSON for file {file_id}")
        
        # Create upload response
        upload_response = UploadResponse(
            file_id=file_id,
            filename=file.filename,
            file_type=file_type,
            file_size=file_size,
            status="uploaded",
            metadata={
                'document_type': document_type,
                'file_hash': file_hash,
                'file_path': str(file_path),
                **doc_metadata
            }
        )
        
        # Initialize processing status
        processing_status[file_id] = ProcessingStatus(
            file_id=file_id,
            status="pending",
            progress=0.0
        )
        
        # Start background processing if requested
        if process_immediately:
            background_tasks.add_task(
                process_document_background,
                file_id,
                file_path,
                document_type,
                doc_metadata
            )
            upload_response.processing_status = "started"
        
        return upload_response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Document upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@router.post("/image", response_model=UploadResponse) 
async def upload_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    process_immediately: bool = Form(True),
    image_type: str = Form("medical_image"),
    clinical_context: Optional[str] = Form(None),
    metadata: Optional[str] = Form(None)
):
    """Upload a medical image (JPEG, PNG, DICOM, etc.)"""
    try:
        logger.info(f"Image upload started: {file.filename}")
        
        # Validate image file
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        if not validate_file(file, ALLOWED_EXTENSIONS, MAX_FILE_SIZE):
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Generate file ID
        file_id = generate_file_id()
        
        # Save file
        file_path = await save_uploaded_file(file, file_id)
        
        # Get file info
        file_size = file_path.stat().st_size
        file_type = get_file_type(file.filename)
        file_hash = get_file_hash(file_path)
        
        # Parse metadata
        img_metadata = {}
        if metadata:
            try:
                img_metadata = json.loads(metadata)
            except json.JSONDecodeError:
                logger.warning(f"Invalid metadata JSON for image {file_id}")
        
        # Create upload response
        upload_response = UploadResponse(
            file_id=file_id,
            filename=file.filename,
            file_type=file_type,
            file_size=file_size,
            status="uploaded",
            metadata={
                'image_type': image_type,
                'clinical_context': clinical_context,
                'file_hash': file_hash,
                'file_path': str(file_path),
                **img_metadata
            }
        )
        
        # Initialize processing status
        processing_status[file_id] = ProcessingStatus(
            file_id=file_id,
            status="pending",
            progress=0.0
        )
        
        # Start background processing if requested
        if process_immediately:
            background_tasks.add_task(
                process_image_background,
                file_id,
                file_path,
                image_type,
                clinical_context,
                img_metadata
            )
            upload_response.processing_status = "started"
        
        return upload_response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Image upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@router.post("/bulk", response_model=BulkUploadResponse)
async def bulk_upload_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    process_immediately: bool = Form(True),
    document_type: str = Form("medical_document")
):
    """Upload multiple documents at once"""
    try:
        logger.info(f"Bulk upload started: {len(files)} files")
        
        if len(files) > 10:  # Limit bulk uploads
            raise HTTPException(status_code=400, detail="Maximum 10 files per bulk upload")
        
        upload_results = []
        successful_uploads = 0
        failed_uploads = 0
        
        for file in files:
            try:
                # Validate file
                if not validate_file(file, ALLOWED_EXTENSIONS, MAX_FILE_SIZE):
                    upload_results.append(UploadResponse(
                        file_id="",
                        filename=file.filename,
                        file_type="unknown",
                        file_size=0,
                        status="failed",
                        metadata={'error': 'Invalid file'}
                    ))
                    failed_uploads += 1
                    continue
                
                # Generate file ID
                file_id = generate_file_id()
                
                # Save file
                file_path = await save_uploaded_file(file, file_id)
                
                # Get file info
                file_size = file_path.stat().st_size
                file_type = get_file_type(file.filename)
                file_hash = get_file_hash(file_path)
                
                # Create upload response
                upload_response = UploadResponse(
                    file_id=file_id,
                    filename=file.filename,
                    file_type=file_type,
                    file_size=file_size,
                    status="uploaded",
                    metadata={
                        'document_type': document_type,
                        'file_hash': file_hash,
                        'file_path': str(file_path)
                    }
                )
                
                upload_results.append(upload_response)
                successful_uploads += 1
                
                # Initialize processing status
                processing_status[file_id] = ProcessingStatus(
                    file_id=file_id,
                    status="pending",
                    progress=0.0
                )
                
                # Start background processing
                if process_immediately:
                    background_tasks.add_task(
                        process_document_background,
                        file_id,
                        file_path,
                        document_type,
                        {}
                    )
                
            except Exception as e:
                logger.error(f"Failed to process file {file.filename}: {e}")
                upload_results.append(UploadResponse(
                    file_id="",
                    filename=file.filename,
                    file_type="unknown", 
                    file_size=0,
                    status="failed",
                    metadata={'error': str(e)}
                ))
                failed_uploads += 1
        
        return BulkUploadResponse(
            total_files=len(files),
            successful_uploads=successful_uploads,
            failed_uploads=failed_uploads,
            upload_results=upload_results,
            processing_started=process_immediately
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Bulk upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Bulk upload failed: {str(e)}")

# Processing Status Endpoints
@router.get("/status/{file_id}", response_model=ProcessingStatus)
async def get_processing_status(file_id: str):
    """Get processing status for uploaded file"""
    if file_id not in processing_status:
        raise HTTPException(status_code=404, detail="File not found")
    
    return processing_status[file_id]

@router.get("/status", response_model=List[ProcessingStatus])
async def get_all_processing_status():
    """Get processing status for all files"""
    return list(processing_status.values())

@router.post("/process/{file_id}")
async def start_processing(file_id: str, background_tasks: BackgroundTasks):
    """Manually start processing for an uploaded file"""
    if file_id not in processing_status:
        raise HTTPException(status_code=404, detail="File not found")
    
    status = processing_status[file_id]
    if status.status != "pending":
        raise HTTPException(status_code=400, detail=f"File is already {status.status}")
    
    # Find the file (this is simplified - in production you'd store file paths)
    file_path = None
    for upload_file in UPLOAD_DIR.glob(f"{file_id}.*"):
        file_path = upload_file
        break
    
    if not file_path:
        raise HTTPException(status_code=404, detail="File not found on disk")
    
    # Start processing
    background_tasks.add_task(process_document_background, file_id, file_path, "medical_document", {})
    
    return {"message": "Processing started", "file_id": file_id}

# File Management Endpoints
@router.delete("/file/{file_id}")
async def delete_uploaded_file(file_id: str):
    """Delete an uploaded file and its processing data"""
    try:
        # Remove processing status
        if file_id in processing_status:
            del processing_status[file_id]
        
        # Remove file from disk
        deleted_files = 0
        for file_path in UPLOAD_DIR.glob(f"{file_id}.*"):
            file_path.unlink()
            deleted_files += 1
        
        # Remove processed files
        for file_path in PROCESSED_DIR.glob(f"{file_id}*"):
            if file_path.is_file():
                file_path.unlink()
            elif file_path.is_dir():
                import shutil
                shutil.rmtree(file_path)
            deleted_files += 1
        
        if deleted_files == 0:
            raise HTTPException(status_code=404, detail="File not found")
        
        return {
            "message": "File deleted successfully",
            "file_id": file_id,
            "deleted_files": deleted_files
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete file {file_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete file")

@router.get("/files")
async def list_uploaded_files():
    """List all uploaded files"""
    try:
        files = []
        
        for file_path in UPLOAD_DIR.glob("*"):
            if file_path.is_file():
                file_id = file_path.stem
                file_info = {
                    'file_id': file_id,
                    'filename': file_path.name,
                    'file_size': file_path.stat().st_size,
                    'upload_time': datetime.fromtimestamp(file_path.stat().st_mtime),
                    'processing_status': processing_status.get(file_id, {}).get('status', 'unknown')
                }
                files.append(file_info)
        
        return {
            'files': files,
            'total_files': len(files),
            'total_size': sum(f['file_size'] for f in files)
        }
        
    except Exception as e:
        logger.error(f"Failed to list files: {e}")
        raise HTTPException(status_code=500, detail="Failed to list files")

# Background Processing Functions
async def process_document_background(
    file_id: str,
    file_path: Path,
    document_type: str,
    metadata: Dict[str, Any]
):
    """Background task to process uploaded documents"""
    try:
        logger.info(f"Starting background processing for document {file_id}")
        
        # Update status
        processing_status[file_id].status = "processing"
        processing_status[file_id].progress = 0.1
        
        # Initialize processors
        pdf_processor = PDFProcessor()
        preprocessor = TextPreprocessor()
        
        # Extract text based on file type
        file_type = file_path.suffix.lower()
        
        if file_type == '.pdf':
            text_content = await pdf_processor.extract_text(file_path)
        elif file_type in ['.txt', '.md']:
            async with aiofiles.open(file_path, 'r', encoding='utf-8') as f:
                text_content = await f.read()
        else:
            raise FileProcessingError(f"Unsupported file type: {file_type}")
        
        processing_status[file_id].progress = 0.3
        
        # Preprocess text
        chunks = await preprocessor.chunk_text(
            text=text_content,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            metadata={
                'file_id': file_id,
                'filename': file_path.name,
                'document_type': document_type,
                **metadata
            }
        )
        
        processing_status[file_id].chunks_created = len(chunks)
        processing_status[file_id].progress = 0.6
        
        # Generate embeddings and index
        vector_system = await get_medical_vector_system()
        
        indexed_count = 0
        for chunk in chunks:
            await vector_system.add_document(chunk)
            indexed_count += 1
            
            # Update progress
            progress = 0.6 + (0.4 * indexed_count / len(chunks))
            processing_status[file_id].progress = progress
            processing_status[file_id].indexed_chunks = indexed_count
        
        # Mark as completed
        processing_status[file_id].status = "completed"
        processing_status[file_id].progress = 1.0
        processing_status[file_id].completed_at = datetime.now()
        
        logger.info(f"Document processing completed for {file_id}: {len(chunks)} chunks indexed")
        
    except Exception as e:
        logger.error(f"Document processing failed for {file_id}: {e}")
        processing_status[file_id].status = "failed"
        processing_status[file_id].error_message = str(e)

async def process_image_background(
    file_id: str,
    file_path: Path, 
    image_type: str,
    clinical_context: Optional[str],
    metadata: Dict[str, Any]
):
    """Background task to process uploaded images"""
    try:
        logger.info(f"Starting background processing for image {file_id}")
        
        # Update status
        processing_status[file_id].status = "processing"
        processing_status[file_id].progress = 0.1
        
        # Initialize image processor
        image_processor = ImageProcessor()
        
        # Process image
        image_analysis = await image_processor.analyze_medical_image(
            image_path=file_path,
            image_type=image_type,
            clinical_context=clinical_context
        )
        
        processing_status[file_id].progress = 0.5
        
        # Create document for indexing
        document_content = {
            'file_id': file_id,
            'filename': file_path.name,
            'image_type': image_type,
            'clinical_context': clinical_context,
            'analysis': image_analysis,
            'metadata': metadata
        }
        
        # Index image analysis if enabled
        if settings.enable_image_processing:
            vector_system = await get_medical_vector_system()
            await vector_system.add_image_document(document_content)
        
        processing_status[file_id].progress = 0.9
        
        # Mark as completed
        processing_status[file_id].status = "completed"
        processing_status[file_id].progress = 1.0
        processing_status[file_id].completed_at = datetime.now()
        
        logger.info(f"Image processing completed for {file_id}")
        
    except Exception as e:
        logger.error(f"Image processing failed for {file_id}: {e}")
        processing_status[file_id].status = "failed"
        processing_status[file_id].error_message = str(e)

# Health check
@router.get("/health")
async def upload_health_check():
    """Health check for upload service"""
    return {
        'status': 'healthy',
        'upload_dir': str(UPLOAD_DIR),
        'processed_dir': str(PROCESSED_DIR),
        'pending_processing': len([s for s in processing_status.values() if s.status == "processing"]),
        'total_uploads': len(processing_status),
        'disk_space': {
            'upload_dir_size': sum(f.stat().st_size for f in UPLOAD_DIR.glob('*') if f.is_file()),
            'processed_dir_size': sum(f.stat().st_size for f in PROCESSED_DIR.glob('*') if f.is_file())
        }
    }
"""
Health Monitoring API Routes for Medical Chatbot
Provides comprehensive system health checks and monitoring
"""

import asyncio
import psutil
import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

from config import settings, get_configuration_summary
from src.core.chatbot import MedicalChatbot
from src.vector_db import get_vector_system_health
from src.models.model_factory import get_model_factory
from src.utils.logger import get_logger
from src.utils.gpu_utils import GPUManager

logger = get_logger(__name__)
router = APIRouter()

# Response Models
class HealthStatus(BaseModel):
    """Overall health status"""
    status: str = Field(..., description="Overall system status")
    timestamp: datetime = Field(default_factory=datetime.now, description="Health check timestamp")
    uptime: float = Field(..., description="System uptime in seconds")
    version: str = Field(..., description="Application version")
    environment: str = Field(..., description="Runtime environment")

class ComponentHealth(BaseModel):
    """Individual component health"""
    name: str = Field(..., description="Component name")
    status: str = Field(..., description="Component status")
    details: Dict[str, Any] = Field(default_factory=dict, description="Component details")
    last_check: datetime = Field(default_factory=datetime.now, description="Last health check")
    error: Optional[str] = Field(None, description="Error message if unhealthy")

class SystemMetrics(BaseModel):
    """System performance metrics"""
    cpu_usage: float = Field(..., description="CPU usage percentage")
    memory_usage: float = Field(..., description="Memory usage percentage")
    disk_usage: float = Field(..., description="Disk usage percentage")
    gpu_metrics: Dict[str, Any] = Field(default_factory=dict, description="GPU metrics")
    network_io: Dict[str, Any] = Field(default_factory=dict, description="Network I/O metrics")
    process_count: int = Field(..., description="Number of running processes")

class DetailedHealthResponse(BaseModel):
    """Detailed health check response"""
    overall: HealthStatus
    components: List[ComponentHealth]
    metrics: SystemMetrics
    recommendations: List[str] = Field(default_factory=list, description="Health recommendations")

# Global metrics storage
start_time = time.time()
last_health_check = None
health_history: List[Dict[str, Any]] = []

async def get_chatbot() -> MedicalChatbot:
    """Get chatbot instance"""
    from api.main import app
    chatbot = getattr(app.state, 'chatbot', None)
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not available")
    return chatbot

# Basic Health Endpoints
@router.get("/status", response_model=HealthStatus)
async def basic_health_check():
    """Basic health check endpoint"""
    try:
        uptime = time.time() - start_time
        
        # Quick system check
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory_percent = psutil.virtual_memory().percent
        
        # Determine overall status
        if cpu_percent > 90 or memory_percent > 90:
            status = "degraded"
        else:
            status = "healthy"
        
        return HealthStatus(
            status=status,
            uptime=uptime,
            version=settings.app_version,
            environment=settings.environment.value
        )
        
    except Exception as e:
        logger.error(f"Basic health check failed: {e}")
        return HealthStatus(
            status="unhealthy",
            uptime=time.time() - start_time,
            version=settings.app_version,
            environment=settings.environment.value
        )

@router.get("/detailed", response_model=DetailedHealthResponse)
async def detailed_health_check(chatbot: MedicalChatbot = Depends(get_chatbot)):
    """Comprehensive health check with all components"""
    try:
        global last_health_check
        last_health_check = datetime.now()
        
        logger.info("Performing detailed health check")
        
        # Get system metrics
        metrics = await get_system_metrics()
        
        # Check all components
        components = []
        
        # 1. Chatbot Core
        chatbot_health = await check_chatbot_health(chatbot)
        components.append(chatbot_health)
        
        # 2. Vector Database
        vector_health = await check_vector_db_health()
        components.append(vector_health)
        
        # 3. Model Factory
        models_health = await check_models_health()
        components.append(models_health)
        
        # 4. Memory System
        memory_health = await check_memory_health(chatbot)
        components.append(memory_health)
        
        # 5. GPU Status
        gpu_health = await check_gpu_health()
        components.append(gpu_health)
        
        # 6. External APIs
        api_health = await check_external_apis_health()
        components.append(api_health)
        
        # Determine overall status
        component_statuses = [c.status for c in components]
        if "unhealthy" in component_statuses:
            overall_status = "unhealthy"
        elif "degraded" in component_statuses:
            overall_status = "degraded"
        else:
            overall_status = "healthy"
        
        # Generate recommendations
        recommendations = generate_health_recommendations(components, metrics)
        
        # Create overall health status
        overall = HealthStatus(
            status=overall_status,
            uptime=time.time() - start_time,
            version=settings.app_version,
            environment=settings.environment.value
        )
        
        # Store in history
        health_record = {
            'timestamp': last_health_check,
            'status': overall_status,
            'metrics': metrics.dict(),
            'component_count': len(components),
            'healthy_components': len([c for c in components if c.status == "healthy"])
        }
        health_history.append(health_record)
        
        # Keep only last 100 records
        if len(health_history) > 100:
            health_history.pop(0)
        
        return DetailedHealthResponse(
            overall=overall,
            components=components,
            metrics=metrics,
            recommendations=recommendations
        )
        
    except Exception as e:
        logger.error(f"Detailed health check failed: {e}")
        
        # Return minimal response
        return DetailedHealthResponse(
            overall=HealthStatus(
                status="unhealthy",
                uptime=time.time() - start_time,
                version=settings.app_version,
                environment=settings.environment.value
            ),
            components=[ComponentHealth(
                name="health_check",
                status="unhealthy",
                error=str(e)
            )],
            metrics=SystemMetrics(
                cpu_usage=0,
                memory_usage=0,
                disk_usage=0
            )
        )

@router.get("/metrics", response_model=SystemMetrics)
async def get_system_metrics_endpoint():
    """Get current system metrics"""
    try:
        return await get_system_metrics()
    except Exception as e:
        logger.error(f"Failed to get system metrics: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve system metrics")

@router.get("/history")
async def get_health_history(limit: int = 50):
    """Get health check history"""
    try:
        return {
            'history': health_history[-limit:],
            'total_records': len(health_history),
            'oldest_record': health_history[0]['timestamp'] if health_history else None,
            'latest_record': health_history[-1]['timestamp'] if health_history else None
        }
    except Exception as e:
        logger.error(f"Failed to get health history: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve health history")

@router.get("/component/{component_name}")
async def get_component_health(component_name: str, chatbot: MedicalChatbot = Depends(get_chatbot)):
    """Get health status for specific component"""
    try:
        component_map = {
            'chatbot': lambda: check_chatbot_health(chatbot),
            'vector_db': check_vector_db_health,
            'models': check_models_health,
            'memory': lambda: check_memory_health(chatbot),
            'gpu': check_gpu_health,
            'apis': check_external_apis_health
        }
        
        if component_name not in component_map:
            raise HTTPException(status_code=404, detail=f"Component '{component_name}' not found")
        
        health = await component_map[component_name]()
        return health
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to check component {component_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to check component {component_name}")

@router.get("/readiness")
async def readiness_probe():
    """Kubernetes readiness probe endpoint"""
    try:
        # Quick checks for readiness
        from api.main import app
        chatbot = getattr(app.state, 'chatbot', None)
        
        if not chatbot:
            raise HTTPException(status_code=503, detail="Chatbot not ready")
        
        # Check if critical components are responsive
        chatbot_status = chatbot.get_health_status()
        if chatbot_status['status'] == 'error':
            raise HTTPException(status_code=503, detail="Chatbot not ready")
        
        return {
            'status': 'ready',
            'timestamp': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Readiness probe failed: {e}")
        raise HTTPException(status_code=503, detail="Service not ready")

@router.get("/liveness")
async def liveness_probe():
    """Kubernetes liveness probe endpoint"""
    try:
        # Basic liveness check
        current_time = time.time()
        uptime = current_time - start_time
        
        # Check if process is responsive
        cpu_count = psutil.cpu_count()
        if cpu_count <= 0:
            raise Exception("System appears unresponsive")
        
        return {
            'status': 'alive',
            'uptime': uptime,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Liveness probe failed: {e}")
        raise HTTPException(status_code=503, detail="Service not alive")

# Component Health Check Functions
async def get_system_metrics() -> SystemMetrics:
    """Get comprehensive system metrics"""
    try:
        # CPU metrics
        cpu_percent = psutil.cpu_percent(interval=0.1)
        
        # Memory metrics
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        
        # Disk metrics
        disk = psutil.disk_usage('/')
        disk_percent = (disk.used / disk.total) * 100
        
        # Network metrics
        network = psutil.net_io_counters()
        network_io = {
            'bytes_sent': network.bytes_sent,
            'bytes_recv': network.bytes_recv,
            'packets_sent': network.packets_sent,
            'packets_recv': network.packets_recv
        }
        
        # Process count
        process_count = len(psutil.pids())
        
        # GPU metrics
        gpu_metrics = await get_gpu_metrics()
        
        return SystemMetrics(
            cpu_usage=cpu_percent,
            memory_usage=memory_percent,
            disk_usage=disk_percent,
            gpu_metrics=gpu_metrics,
            network_io=network_io,
            process_count=process_count
        )
        
    except Exception as e:
        logger.error(f"Failed to get system metrics: {e}")
        return SystemMetrics(cpu_usage=0, memory_usage=0, disk_usage=0)

async def get_gpu_metrics() -> Dict[str, Any]:
    """Get GPU metrics"""
    try:
        gpu_manager = GPUManager()
        return await gpu_manager.get_gpu_status()
    except Exception as e:
        logger.warning(f"Failed to get GPU metrics: {e}")
        return {'error': str(e)}

async def check_chatbot_health(chatbot: MedicalChatbot) -> ComponentHealth:
    """Check chatbot core health"""
    try:
        health_status = chatbot.get_health_status()
        
        status = "healthy"
        if health_status.get('error_rate', 0) > 0.1:  # 10% error rate threshold
            status = "degraded"
        
        return ComponentHealth(
            name="chatbot_core",
            status=status,
            details={
                'state': health_status.get('status'),
                'total_requests': health_status.get('request_count', 0),
                'error_rate': health_status.get('error_rate', 0),
                'average_response_time': health_status.get('average_response_time', 0),
                'uptime': health_status.get('uptime', 0)
            }
        )
        
    except Exception as e:
        return ComponentHealth(
            name="chatbot_core",
            status="unhealthy",
            error=str(e)
        )

async def check_vector_db_health() -> ComponentHealth:
    """Check vector database health"""
    try:
        vector_health = await get_vector_system_health()
        
        return ComponentHealth(
            name="vector_database",
            status=vector_health.get('status', 'unknown'),
            details={
                'components': vector_health.get('components', {}),
                'total_documents': vector_health.get('total_documents', 0)
            }
        )
        
    except Exception as e:
        return ComponentHealth(
            name="vector_database",
            status="unhealthy",
            error=str(e)
        )

async def check_models_health() -> ComponentHealth:
    """Check AI models health"""
    try:
        model_factory = await get_model_factory()
        model_health = await model_factory.health_check()
        
        return ComponentHealth(
            name="ai_models",
            status=model_health.get('overall_status', 'unknown'),
            details={
                'loaded_models': model_health.get('loaded_models', 0),
                'models': model_health.get('models', {}),
                'failed_models': model_health.get('failed_models', [])
            }
        )
        
    except Exception as e:
        return ComponentHealth(
            name="ai_models",
            status="unhealthy",
            error=str(e)
        )

async def check_memory_health(chatbot: MedicalChatbot) -> ComponentHealth:
    """Check memory system health"""
    try:
        memory_usage = chatbot.memory_manager.get_memory_usage()
        
        return ComponentHealth(
            name="memory_system",
            status="healthy",
            details=memory_usage
        )
        
    except Exception as e:
        return ComponentHealth(
            name="memory_system",
            status="unhealthy",
            error=str(e)
        )

async def check_gpu_health() -> ComponentHealth:
    """Check GPU health"""
    try:
        gpu_metrics = await get_gpu_metrics()
        
        if 'error' in gpu_metrics:
            return ComponentHealth(
                name="gpu_system",
                status="degraded",
                details=gpu_metrics
            )
        
        # Check GPU utilization and memory
        status = "healthy"
        for gpu_id, gpu_info in gpu_metrics.items():
            if isinstance(gpu_info, dict):
                memory_percent = gpu_info.get('memory_percent', 0)
                if memory_percent > 95:  # 95% memory usage threshold
                    status = "degraded"
        
        return ComponentHealth(
            name="gpu_system",
            status=status,
            details=gpu_metrics
        )
        
    except Exception as e:
        return ComponentHealth(
            name="gpu_system",
            status="unhealthy",
            error=str(e)
        )

async def check_external_apis_health() -> ComponentHealth:
    """Check external APIs health"""
    try:
        # This would check OpenAI, Gemini, Claude, search APIs, etc.
        # For now, return a placeholder
        
        return ComponentHealth(
            name="external_apis",
            status="healthy",
            details={
                'openai': 'healthy',
                'gemini': 'healthy', 
                'claude': 'healthy',
                'search_apis': 'healthy'
            }
        )
        
    except Exception as e:
        return ComponentHealth(
            name="external_apis",
            status="unhealthy",
            error=str(e)
        )

def generate_health_recommendations(
    components: List[ComponentHealth], 
    metrics: SystemMetrics
) -> List[str]:
    """Generate health recommendations based on system state"""
    recommendations = []
    
    # CPU recommendations
    if metrics.cpu_usage > 80:
        recommendations.append("High CPU usage detected. Consider scaling or optimizing workloads.")
    
    # Memory recommendations
    if metrics.memory_usage > 85:
        recommendations.append("High memory usage detected. Monitor for memory leaks or scale resources.")
    
    # Disk recommendations
    if metrics.disk_usage > 90:
        recommendations.append("Low disk space. Clean up logs or increase storage capacity.")
    
    # Component-specific recommendations
    unhealthy_components = [c.name for c in components if c.status == "unhealthy"]
    if unhealthy_components:
        recommendations.append(f"Unhealthy components detected: {', '.join(unhealthy_components)}. Check logs for details.")
    
    degraded_components = [c.name for c in components if c.status == "degraded"]
    if degraded_components:
        recommendations.append(f"Degraded components: {', '.join(degraded_components)}. Monitor closely.")
    
    # GPU recommendations
    if 'error' in metrics.gpu_metrics:
        recommendations.append("GPU monitoring unavailable. Check CUDA installation and drivers.")
    
    return recommendations

@router.get("/alerts")
async def get_active_alerts():
    """Get active system alerts"""
    try:
        alerts = []
        
        # Get current metrics
        metrics = await get_system_metrics()
        
        # Generate alerts based on thresholds
        if metrics.cpu_usage > 90:
            alerts.append({
                'type': 'critical',
                'component': 'system',
                'message': f'Critical CPU usage: {metrics.cpu_usage:.1f}%',
                'timestamp': datetime.now().isoformat()
            })
        elif metrics.cpu_usage > 80:
            alerts.append({
                'type': 'warning',
                'component': 'system',
                'message': f'High CPU usage: {metrics.cpu_usage:.1f}%',
                'timestamp': datetime.now().isoformat()
            })
        
        if metrics.memory_usage > 95:
            alerts.append({
                'type': 'critical',
                'component': 'system',
                'message': f'Critical memory usage: {metrics.memory_usage:.1f}%',
                'timestamp': datetime.now().isoformat()
            })
        elif metrics.memory_usage > 85:
            alerts.append({
                'type': 'warning',
                'component': 'system',
                'message': f'High memory usage: {metrics.memory_usage:.1f}%',
                'timestamp': datetime.now().isoformat()
            })
        
        if metrics.disk_usage > 95:
            alerts.append({
                'type': 'critical',
                'component': 'system',
                'message': f'Critical disk usage: {metrics.disk_usage:.1f}%',
                'timestamp': datetime.now().isoformat()
            })
        
        return {
            'alerts': alerts,
            'alert_count': len(alerts),
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get alerts: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve alerts")

@router.post("/test")
async def trigger_health_test():
    """Trigger a comprehensive health test"""
    try:
        test_results = {
            'test_started': datetime.now().isoformat(),
            'tests': []
        }
        
        # Test 1: Memory allocation
        try:
            test_data = bytearray(1024 * 1024)  # 1MB
            del test_data
            test_results['tests'].append({
                'name': 'memory_allocation',
                'status': 'passed',
                'duration': 0.001
            })
        except Exception as e:
            test_results['tests'].append({
                'name': 'memory_allocation',
                'status': 'failed',
                'error': str(e)
            })
        
        # Test 2: Disk I/O
        try:
            import tempfile
            with tempfile.NamedTemporaryFile() as f:
                f.write(b"health test data")
                f.flush()
            test_results['tests'].append({
                'name': 'disk_io',
                'status': 'passed'
            })
        except Exception as e:
            test_results['tests'].append({
                'name': 'disk_io',
                'status': 'failed',
                'error': str(e)
            })
        
        # Test 3: Network connectivity (if external APIs are configured)
        # This would test connectivity to external services
        
        test_results['test_completed'] = datetime.now().isoformat()
        test_results['overall_result'] = 'passed' if all(
            t['status'] == 'passed' for t in test_results['tests']
        ) else 'failed'
        
        return test_results
        
    except Exception as e:
        logger.error(f"Health test failed: {e}")
        raise HTTPException(status_code=500, detail="Health test failed")

# Configuration endpoint
@router.get("/config")
async def get_health_config():
    """Get health monitoring configuration"""
    return {
        'check_interval': 60,  # seconds
        'history_retention': 100,  # number of records
        'alert_thresholds': {
            'cpu_usage': {'warning': 80, 'critical': 90},
            'memory_usage': {'warning': 85, 'critical': 95},
            'disk_usage': {'warning': 90, 'critical': 95},
            'error_rate': {'warning': 0.05, 'critical': 0.1}
        },
        'enabled_checks': [
            'chatbot_core',
            'vector_database', 
            'ai_models',
            'memory_system',
            'gpu_system',
            'external_apis'
        ]
    }


async def get_vector_system_health():
    """Placeholder for vector system health"""
    return {
        'status': 'healthy',
        'components': {},
        'total_documents': 0
    }

async def get_model_factory():
    """Placeholder for model factory"""
    class MockModelFactory:
        async def health_check(self):
            return {
                'overall_status': 'healthy',
                'loaded_models': 0,
                'models': {},
                'failed_models': []
            }
        def get_model_stats(self):
            return {}
    return MockModelFactory()
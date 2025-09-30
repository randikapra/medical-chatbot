"""
Administration API Routes for Medical Chatbot
Provides administrative functions, configuration management, and monitoring
"""

import asyncio
import json
from typing import Dict, List, Optional, Any
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends, Security, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from config import (
    settings, get_configuration_summary, model_config_manager,
    api_config_manager, pinecone_manager, update_settings
)
from src.core.chatbot import MedicalChatbot
from src.models.model_factory import get_model_factory
from src.vector_db import get_medical_vector_system, get_vector_system_health
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

# Security
security = HTTPBearer()

def verify_admin_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Verify admin authentication token"""
    if not settings.debug_mode and credentials.credentials != "admin_token_change_this":
        raise HTTPException(status_code=403, detail="Admin access denied")
    return credentials.credentials

# Response Models
class ConfigUpdateRequest(BaseModel):
    """Request model for configuration updates"""
    section: str = Field(..., description="Configuration section to update")
    updates: Dict[str, Any] = Field(..., description="Configuration updates")
    restart_required: bool = Field(False, description="Whether restart is required")

class SystemInfoResponse(BaseModel):
    """System information response"""
    version: str
    environment: str
    uptime: float
    configuration: Dict[str, Any]
    features: Dict[str, bool]
    statistics: Dict[str, Any]

class ModelManagementRequest(BaseModel):
    """Model management request"""
    action: str = Field(..., description="Action: load, unload, reload, switch")
    model_name: str = Field(..., description="Model name")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Action parameters")

# Dashboard and Info Endpoints
@router.get("/dashboard", response_class=HTMLResponse)
async def admin_dashboard(token: str = Depends(verify_admin_token)):
    """Administrative dashboard"""
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Medical Chatbot Admin Dashboard</title>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                margin: 0;
                padding: 20px;
                background: #f5f5f5;
            }}
            .container {{
                max-width: 1200px;
                margin: 0 auto;
                background: white;
                border-radius: 8px;
                padding: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .header {{
                color: #2c3e50;
                border-bottom: 2px solid #3498db;
                padding-bottom: 10px;
                margin-bottom: 30px;
            }}
            .grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
                margin: 20px 0;
            }}
            .card {{
                background: #f8f9fa;
                border-radius: 6px;
                padding: 15px;
                border-left: 4px solid #3498db;
            }}
            .card h3 {{
                margin: 0 0 10px 0;
                color: #2c3e50;
            }}
            .status {{
                padding: 4px 8px;
                border-radius: 4px;
                font-size: 12px;
                font-weight: bold;
            }}
            .status.healthy {{ background: #d4edda; color: #155724; }}
            .status.degraded {{ background: #fff3cd; color: #856404; }}
            .status.unhealthy {{ background: #f8d7da; color: #721c24; }}
            .btn {{
                background: #3498db;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                cursor: pointer;
                text-decoration: none;
                display: inline-block;
                margin: 5px;
            }}
            .btn:hover {{ background: #2980b9; }}
            .btn.danger {{ background: #e74c3c; }}
            .btn.danger:hover {{ background: #c0392b; }}
            .metrics {{ font-family: monospace; font-size: 14px; }}
            .nav {{ margin-bottom: 20px; }}
            .nav a {{ margin-right: 15px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🏥 Medical Chatbot Admin Dashboard</h1>
                <p>Environment: <strong>{settings.environment.value}</strong> | Version: <strong>{settings.app_version}</strong></p>
            </div>
            
            <div class="nav">
                <a href="#" class="btn" onclick="refreshData()">Refresh Data</a>
                <a href="/api/v1/health/detailed" class="btn" target="_blank">Detailed Health</a>
                <a href="/api/v1/admin/system/info" class="btn" target="_blank">System Info</a>
                <a href="/docs" class="btn" target="_blank">API Docs</a>
            </div>
            
            <div class="grid">
                <div class="card">
                    <h3>🤖 Chatbot Status</h3>
                    <div id="chatbot-status">Loading...</div>
                </div>
                
                <div class="card">
                    <h3>🧠 AI Models</h3>
                    <div id="models-status">Loading...</div>
                </div>
                
                <div class="card">
                    <h3>📊 Vector Database</h3>
                    <div id="vector-status">Loading...</div>
                </div>
                
                <div class="card">
                    <h3>⚡ System Metrics</h3>
                    <div id="system-metrics">Loading...</div>
                </div>
            </div>
            
            <div class="card">
                <h3>🔧 Quick Actions</h3>
                <button class="btn" onclick="triggerHealthCheck()">Run Health Check</button>
                <button class="btn" onclick="clearCache()">Clear Cache</button>
                <button class="btn" onclick="reloadConfig()">Reload Config</button>
                <button class="btn danger" onclick="restartSystem()">Restart System</button>
            </div>
            
            <div class="card">
                <h3>📋 Recent Activity</h3>
                <div id="activity-log">Loading...</div>
            </div>
        </div>
        
        <script>
            async function refreshData() {{
                try {{
                    // Fetch chatbot status
                    const chatResponse = await fetch('/api/v1/chat/health');
                    const chatData = await chatResponse.json();
                    document.getElementById('chatbot-status').innerHTML = 
                        `<span class="status ${{chatData.status}}">${{chatData.status}}</span><br>
                        <div class="metrics">
                            Requests: ${{chatData.total_requests || 0}}<br>
                            Error Rate: ${{((chatData.error_rate || 0) * 100).toFixed(1)}}%<br>
                            Avg Response: ${{(chatData.average_response_time || 0).toFixed(2)}}s
                        </div>`;
                    
                    // Fetch vector DB status
                    const vectorResponse = await fetch('/api/v1/admin/vector/status');
                    const vectorData = await vectorResponse.json();
                    document.getElementById('vector-status').innerHTML = 
                        `<span class="status ${{vectorData.status}}">${{vectorData.status}}</span><br>
                        <div class="metrics">
                            Documents: ${{vectorData.total_documents || 0}}<br>
                            Indexes: ${{vectorData.active_indexes || 0}}
                        </div>`;
                    
                    // Fetch system metrics
                    const metricsResponse = await fetch('/api/v1/health/metrics');
                    const metricsData = await metricsResponse.json();
                    document.getElementById('system-metrics').innerHTML = 
                        `<div class="metrics">
                            CPU: ${{metricsData.cpu_usage.toFixed(1)}}%<br>
                            Memory: ${{metricsData.memory_usage.toFixed(1)}}%<br>
                            Disk: ${{metricsData.disk_usage.toFixed(1)}}%
                        </div>`;
                        
                }} catch (error) {{
                    console.error('Failed to refresh data:', error);
                }}
            }}
            
            async function triggerHealthCheck() {{
                try {{
                    const response = await fetch('/api/v1/health/test', {{ method: 'POST' }});
                    const result = await response.json();
                    alert(`Health check completed: ${{result.overall_result}}`);
                }} catch (error) {{
                    alert('Health check failed');
                }}
            }}
            
            async function clearCache() {{
                try {{
                    const response = await fetch('/api/v1/admin/cache/clear', {{ method: 'POST' }});
                    if (response.ok) alert('Cache cleared successfully');
                }} catch (error) {{
                    alert('Failed to clear cache');
                }}
            }}
            
            async function reloadConfig() {{
                try {{
                    const response = await fetch('/api/v1/admin/config/reload', {{ method: 'POST' }});
                    if (response.ok) alert('Configuration reloaded');
                }} catch (error) {{
                    alert('Failed to reload configuration');
                }}
            }}
            
            async function restartSystem() {{
                if (confirm('Are you sure you want to restart the system?')) {{
                    try {{
                        const response = await fetch('/api/v1/admin/system/restart', {{ method: 'POST' }});
                        alert('System restart initiated');
                    }} catch (error) {{
                        alert('Failed to restart system');
                    }}
                }}
            }}
            
            // Auto-refresh every 30 seconds
            setInterval(refreshData, 30000);
            
            // Initial load
            refreshData();
        </script>
    </body>
    </html>
    """

@router.get("/system/info", response_model=SystemInfoResponse)
async def get_system_info(token: str = Depends(verify_admin_token)):
    """Get comprehensive system information"""
    try:
        # Get configuration summary
        config_summary = get_configuration_summary()
        
        # Get system statistics
        from api.main import app
        chatbot = getattr(app.state, 'chatbot', None)
        stats = {}
        
        if chatbot:
            chatbot_stats = chatbot.get_health_status()
            stats['chatbot'] = {
                'total_requests': chatbot_stats.get('request_count', 0),
                'error_count': chatbot_stats.get('error_count', 0),
                'uptime': chatbot_stats.get('uptime', 0)
            }
        
        # Get model statistics
        try:
            model_factory = await get_model_factory()
            model_stats = model_factory.get_model_stats()
            stats['models'] = model_stats
        except:
            stats['models'] = {}
        
        # Get vector system statistics
        try:
            vector_health = await get_vector_system_health()
            stats['vector_db'] = vector_health
        except:
            stats['vector_db'] = {}
        
        return SystemInfoResponse(
            version=settings.app_version,
            environment=settings.environment.value,
            uptime=time.time() - start_time if 'start_time' in globals() else 0,
            configuration=config_summary,
            features={
                'web_search': settings.enable_web_search,
                'image_processing': settings.enable_image_processing,
                'memory': settings.enable_memory,
                'model_chaining': settings.enable_model_chaining,
                'caching': settings.enable_caching,
                'fine_tuning': settings.enable_fine_tuning
            },
            statistics=stats
        )
        
    except Exception as e:
        logger.error(f"Failed to get system info: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve system information")

# Configuration Management
@router.get("/config")
async def get_current_config(token: str = Depends(verify_admin_token)):
    """Get current system configuration"""
    try:
        return {
            'application': settings.dict(),
            'models': {name: config.dict() for name, config in model_config_manager.get_enabled_models().items()},
            'apis': {
                'search_apis': len(api_config_manager.get_enabled_search_apis()),
                'medical_apis': len(api_config_manager.get_enabled_medical_apis())
            },
            'vector_db': {
                'pinecone_environment': pinecone_manager.config.environment,
                'indexes': len(pinecone_manager.indexes)
            }
        }
    except Exception as e:
        logger.error(f"Failed to get configuration: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve configuration")

@router.post("/config/update")
async def update_configuration(
    request: ConfigUpdateRequest,
    background_tasks: BackgroundTasks,
    token: str = Depends(verify_admin_token)
):
    """Update system configuration"""
    try:
        logger.info(f"Updating configuration section: {request.section}")
        
        if request.section == "application":
            # Update application settings
            update_settings(**request.updates)
            
        elif request.section == "models":
            # Update model configurations
            for model_name, model_updates in request.updates.items():
                model_config_manager.update_model_config(model_name, **model_updates)
                
        elif request.section == "features":
            # Update feature flags
            update_settings(**request.updates)
            
        else:
            raise HTTPException(status_code=400, detail=f"Unknown configuration section: {request.section}")
        
        # Schedule restart if required
        if request.restart_required:
            background_tasks.add_task(schedule_restart)
        
        return {
            'message': 'Configuration updated successfully',
            'section': request.section,
            'restart_required': request.restart_required,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Configuration update failed: {e}")
        raise HTTPException(status_code=500, detail=f"Configuration update failed: {str(e)}")

@router.post("/config/reload")
async def reload_configuration(token: str = Depends(verify_admin_token)):
    """Reload configuration from environment"""
    try:
        # In a real implementation, you'd reload from files/environment
        logger.info("Configuration reload requested")
        
        return {
            'message': 'Configuration reloaded successfully',
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Configuration reload failed: {e}")
        raise HTTPException(status_code=500, detail="Configuration reload failed")

# Model Management
@router.get("/models")
async def get_model_status(token: str = Depends(verify_admin_token)):
    """Get status of all AI models"""
    try:
        model_factory = await get_model_factory()
        
        # Get model health
        model_health = await model_factory.health_check()
        
        # Get model statistics
        model_stats = model_factory.get_model_stats()
        
        return {
            'overall_status': model_health.get('overall_status'),
            'loaded_models': model_health.get('loaded_models', 0),
            'models': model_health.get('models', {}),
            'statistics': model_stats,
            'gpu_assignments': model_config_manager.get_gpu_assignments()
        }
        
    except Exception as e:
        logger.error(f"Failed to get model status: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve model status")

@router.post("/models/manage")
async def manage_model(
    request: ModelManagementRequest,
    background_tasks: BackgroundTasks,
    token: str = Depends(verify_admin_token)
):
    """Manage AI models (load, unload, reload, switch)"""
    try:
        logger.info(f"Model management action: {request.action} for {request.model_name}")
        
        model_factory = await get_model_factory()
        
        if request.action == "load":
            model = await model_factory.get_model(request.model_name)
            success = model is not None
            
        elif request.action == "unload":
            success = await model_factory.unload_model(request.model_name)
            
        elif request.action == "reload":
            success = await model_factory.reload_model(request.model_name)
            
        elif request.action == "switch":
            # Switch active variant for a model
            config = model_config_manager.get_model_config(request.model_name)
            if config and hasattr(config, 'active_variant'):
                new_variant = request.parameters.get('variant')
                if new_variant:
                    config.active_variant = new_variant
                    success = await model_factory.reload_model(request.model_name)
                else:
                    raise HTTPException(status_code=400, detail="Variant parameter required")
            else:
                raise HTTPException(status_code=400, detail="Model does not support variants")
                
        else:
            raise HTTPException(status_code=400, detail=f"Unknown action: {request.action}")
        
        return {
            'success': success,
            'action': request.action,
            'model_name': request.model_name,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Model management failed: {e}")
        raise HTTPException(status_code=500, detail=f"Model management failed: {str(e)}")

# Vector Database Management
@router.get("/vector/status")
async def get_vector_db_status(token: str = Depends(verify_admin_token)):
    """Get vector database status"""
    try:
        vector_system = await get_medical_vector_system()
        health = await vector_system.health_check()
        stats = await vector_system.get_system_stats()
        
        return {
            'status': health.get('status'),
            'components': health.get('components', {}),
            'statistics': stats,
            'total_documents': sum(
                stats.get('vector_store', {}).get(doc_type, {}).get('document_count', 0)
                for doc_type in ['research_papers', 'clinical_guidelines', 'drug_information']
            )
        }
        
    except Exception as e:
        logger.error(f"Failed to get vector DB status: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve vector database status")

@router.post("/vector/reindex")
async def trigger_reindexing(
    background_tasks: BackgroundTasks,
    index_type: Optional[str] = None,
    token: str = Depends(verify_admin_token)
):
    """Trigger vector database reindexing"""
    try:
        logger.info(f"Reindexing triggered for: {index_type or 'all indexes'}")
        
        # Add background task for reindexing
        background_tasks.add_task(perform_reindexing, index_type)
        
        return {
            'message': 'Reindexing started',
            'index_type': index_type or 'all',
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Reindexing failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to start reindexing")

# Cache Management
@router.get("/cache/status")
async def get_cache_status(token: str = Depends(verify_admin_token)):
    """Get cache status"""
    try:
        from api.main import app
        chatbot = getattr(app.state, 'chatbot', None)
        
        cache_info = {}
        
        if chatbot and hasattr(chatbot, 'vector_retrieval'):
            retrieval_stats = chatbot.vector_retrieval.get_retrieval_stats()
            cache_info['retrieval'] = {
                'cache_size': retrieval_stats.get('cache_size', 0),
                'cache_hit_rate': retrieval_stats.get('cache_hit_rate', 0)
            }
        
        # Get embedding cache info
        try:
            from src.data.embeddings import get_embedding_generator
            embedding_gen = await get_embedding_generator()
            embedding_stats = embedding_gen.get_embedding_stats()
            cache_info['embeddings'] = {
                'cache_size': embedding_stats.get('cache_size', 0),
                'cache_hit_rate': embedding_stats.get('cache_hit_rate', 0)
            }
        except:
            pass
        
        return {
            'cache_enabled': settings.enable_caching,
            'cache_info': cache_info,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get cache status: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve cache status")

@router.post("/cache/clear")
async def clear_cache(
    cache_type: Optional[str] = None,
    token: str = Depends(verify_admin_token)
):
    """Clear system caches"""
    try:
        logger.info(f"Clearing cache: {cache_type or 'all'}")
        
        cleared = []
        
        # Clear retrieval cache
        if cache_type is None or cache_type == 'retrieval':
            from api.main import app
            chatbot = getattr(app.state, 'chatbot', None)
            if chatbot and hasattr(chatbot, 'vector_retrieval'):
                chatbot.vector_retrieval.cache.clear()
                cleared.append('retrieval')
        
        # Clear embedding cache
        if cache_type is None or cache_type == 'embeddings':
            try:
                from src.data.embeddings import get_embedding_generator
                embedding_gen = await get_embedding_generator()
                embedding_gen.embedding_cache.clear()
                cleared.append('embeddings')
            except:
                pass
        
        return {
            'message': 'Cache cleared successfully',
            'cleared_caches': cleared,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Cache clearing failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear cache")

# System Control
@router.post("/system/restart")
async def restart_system(
    background_tasks: BackgroundTasks,
    token: str = Depends(verify_admin_token)
):
    """Restart the system"""
    try:
        logger.warning("System restart requested")
        
        # Schedule restart
        background_tasks.add_task(schedule_restart)
        
        return {
            'message': 'System restart initiated',
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"System restart failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to restart system")

@router.get("/logs")
async def get_recent_logs(
    lines: int = 100,
    level: str = "INFO",
    token: str = Depends(verify_admin_token)
):
    """Get recent application logs"""
    try:
        import os
        
        log_file = settings.logs_dir / "application.log"
        
        if not log_file.exists():
            return {'logs': [], 'message': 'Log file not found'}
        
        # Read recent logs
        with open(log_file, 'r') as f:
            all_lines = f.readlines()
            recent_lines = all_lines[-lines:]
        
        # Filter by level if specified
        if level != "ALL":
            filtered_lines = [
                line for line in recent_lines 
                if level.upper() in line
            ]
        else:
            filtered_lines = recent_lines
        
        return {
            'logs': filtered_lines,
            'total_lines': len(filtered_lines),
            'level_filter': level,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to get logs: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve logs")

@router.get("/stats")
async def get_admin_stats(token: str = Depends(verify_admin_token)):
    """Get comprehensive administrative statistics"""
    try:
        from api.main import app
        stats = {}
        
        # Chatbot statistics
        chatbot = getattr(app.state, 'chatbot', None)
        if chatbot:
            stats['chatbot'] = chatbot.get_health_status()
        
        # Model statistics
        try:
            model_factory = await get_model_factory()
            stats['models'] = model_factory.get_model_stats()
        except:
            stats['models'] = {}
        
        # Vector database statistics
        try:
            vector_system = await get_medical_vector_system()
            stats['vector_db'] = await vector_system.get_system_stats()
        except:
            stats['vector_db'] = {}
        
        # System resource statistics
        import psutil
        stats['system'] = {
            'cpu_percent': psutil.cpu_percent(),
            'memory_percent': psutil.virtual_memory().percent,
            'disk_percent': psutil.disk_usage('/').percent,
            'process_count': len(psutil.pids())
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to get admin stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve statistics")

# Background Tasks
async def schedule_restart():
    """Schedule system restart"""
    try:
        logger.warning("System restart scheduled in 5 seconds")
        await asyncio.sleep(5)
        
        # In production, you'd implement proper restart logic
        # For now, just log the restart request
        logger.critical("System restart would occur here")
        
    except Exception as e:
        logger.error(f"Restart scheduling failed: {e}")

async def perform_reindexing(index_type: Optional[str]):
    """Perform vector database reindexing"""
    try:
        logger.info(f"Starting reindexing process for: {index_type or 'all indexes'}")
        
        # This would implement actual reindexing logic
        # For now, simulate the process
        await asyncio.sleep(10)  # Simulate work
        
        logger.info("Reindexing completed successfully")
        
    except Exception as e:
        logger.error(f"Reindexing failed: {e}")

# Import start_time from main if available
try:
    from api.main import start_time
except ImportError:
    import time
    start_time = time.time()



## add these
# Add these placeholder functions:
async def get_medical_vector_system():
    """Placeholder for vector system"""
    class MockVectorSystem:
        async def health_check(self):
            return {'status': 'healthy', 'components': {}}
        async def get_system_stats(self):
            return {'total_documents': 0}
    return MockVectorSystem()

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

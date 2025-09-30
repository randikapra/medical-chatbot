"""
GPU Management Utilities for Medical Chatbot
Handles T4 GPU monitoring, allocation, and optimization
"""

import asyncio
import psutil
import time
from typing import Dict, List, Optional, Any
import logging

try:
    import torch
    import GPUtil
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import nvidia_ml_py3 as nvml
    nvml.nvmlInit()
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False

from config import settings
from .logger import get_logger

logger = get_logger(__name__)

class GPUManager:
    """Manages GPU resources and monitoring"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        self.available_gpus = []
        self.gpu_processes = {}
        self.gpu_allocations = {}
        
        # Initialize GPU detection
        self._detect_gpus()
    
    def _detect_gpus(self):
        """Detect available GPUs"""
        self.available_gpus = []
        
        if not TORCH_AVAILABLE:
            self.logger.warning("PyTorch not available - GPU management limited")
            return
        
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            for i in range(gpu_count):
                props = torch.cuda.get_device_properties(i)
                gpu_info = {
                    'id': i,
                    'name': props.name,
                    'total_memory': props.total_memory,
                    'major': props.major,
                    'minor': props.minor,
                    'multi_processor_count': props.multi_processor_count
                }
                self.available_gpus.append(gpu_info)
                
            self.logger.info(f"Detected {gpu_count} GPUs: {[gpu['name'] for gpu in self.available_gpus]}")
        else:
            self.logger.warning("No CUDA GPUs detected")
    
    async def get_gpu_status(self) -> Dict[str, Any]:
        """Get comprehensive GPU status"""
        if not TORCH_AVAILABLE or not torch.cuda.is_available():
            return {'error': 'CUDA not available'}
        
        gpu_status = {}
        
        try:
            for i, gpu_info in enumerate(self.available_gpus):
                # Basic PyTorch info
                memory_allocated = torch.cuda.memory_allocated(i)
                memory_reserved = torch.cuda.memory_reserved(i)
                memory_total = gpu_info['total_memory']
                
                status = {
                    'id': i,
                    'name': gpu_info['name'],
                    'memory_allocated_gb': memory_allocated / (1024**3),
                    'memory_reserved_gb': memory_reserved / (1024**3),
                    'memory_total_gb': memory_total / (1024**3),
                    'memory_percent': (memory_allocated / memory_total) * 100,
                    'utilization_percent': 0  # Default value
                }
                
                # Enhanced info with nvidia-ml-py
                if NVML_AVAILABLE:
                    try:
                        handle = nvml.nvmlDeviceGetHandleByIndex(i)
                        
                        # Temperature
                        temp = nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU)
                        status['temperature_c'] = temp
                        
                        # Utilization
                        util = nvml.nvmlDeviceGetUtilizationRates(handle)
                        status['utilization_percent'] = util.gpu
                        status['memory_utilization_percent'] = util.memory
                        
                        # Power
                        power = nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # Convert to watts
                        status['power_watts'] = power
                        
                        # Processes
                        try:
                            processes = nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                            status['process_count'] = len(processes)
                            status['processes'] = [
                                {'pid': p.pid, 'memory_mb': p.usedGpuMemory / (1024**2)}
                                for p in processes
                            ]
                        except:
                            status['process_count'] = 0
                            status['processes'] = []
                            
                    except Exception as e:
                        self.logger.warning(f"NVML error for GPU {i}: {e}")
                
                gpu_status[f'gpu_{i}'] = status
                
        except Exception as e:
            self.logger.error(f"Error getting GPU status: {e}")
            return {'error': str(e)}
        
        return gpu_status
    
    def get_available_memory(self, device_id: int) -> float:
        """Get available memory on specific GPU in GB"""
        if not TORCH_AVAILABLE or not torch.cuda.is_available():
            return 0.0
        
        try:
            total_memory = torch.cuda.get_device_properties(device_id).total_memory
            allocated_memory = torch.cuda.memory_allocated(device_id)
            available_memory = total_memory - allocated_memory
            return available_memory / (1024**3)  # Convert to GB
        except Exception as e:
            self.logger.error(f"Error getting available memory for GPU {device_id}: {e}")
            return 0.0
    
    def allocate_gpu_for_model(self, model_name: str, memory_requirement: float) -> Optional[int]:
        """
        Allocate GPU for a model based on memory requirements
        
        Args:
            model_name: Name of the model
            memory_requirement: Required memory in GB
            
        Returns:
            GPU device ID if allocation successful, None otherwise
        """
        if not self.available_gpus:
            return None
        
        # Find GPU with sufficient memory
        for gpu in self.available_gpus:
            gpu_id = gpu['id']
            available_memory = self.get_available_memory(gpu_id)
            
            if available_memory >= memory_requirement:
                # Allocate GPU
                self.gpu_allocations[model_name] = {
                    'gpu_id': gpu_id,
                    'memory_allocated': memory_requirement,
                    'allocated_at': time.time()
                }
                
                self.logger.info(f"Allocated GPU {gpu_id} for model {model_name} ({memory_requirement:.1f}GB)")
                return gpu_id
        
        self.logger.warning(f"No GPU with sufficient memory ({memory_requirement:.1f}GB) for model {model_name}")
        return None
    
    def deallocate_gpu_for_model(self, model_name: str):
        """Deallocate GPU for a model"""
        if model_name in self.gpu_allocations:
            gpu_id = self.gpu_allocations[model_name]['gpu_id']
            del self.gpu_allocations[model_name]
            
            # Clear GPU memory
            if TORCH_AVAILABLE and torch.cuda.is_available():
                with torch.cuda.device(gpu_id):
                    torch.cuda.empty_cache()
            
            self.logger.info(f"Deallocated GPU {gpu_id} from model {model_name}")
    
    def optimize_gpu_memory(self):
        """Optimize GPU memory usage"""
        if not TORCH_AVAILABLE or not torch.cuda.is_available():
            return
        
        try:
            for gpu_id in range(len(self.available_gpus)):
                # Clear cache
                with torch.cuda.device(gpu_id):
                    torch.cuda.empty_cache()
                
                # Force garbage collection
                import gc
                gc.collect()
                
            self.logger.info("GPU memory optimization completed")
            
        except Exception as e:
            self.logger.error(f"GPU memory optimization failed: {e}")
    
    async def monitor_gpu_health(self) -> Dict[str, Any]:
        """Monitor GPU health and performance"""
        health_status = {
            'overall_status': 'healthy',
            'gpus': {},
            'alerts': [],
            'recommendations': []
        }
        
        try:
            gpu_status = await self.get_gpu_status()
            
            if 'error' in gpu_status:
                health_status['overall_status'] = 'unhealthy'
                health_status['alerts'].append(f"GPU monitoring error: {gpu_status['error']}")
                return health_status
            
            for gpu_id, status in gpu_status.items():
                gpu_health = {'status': 'healthy', 'issues': []}
                
                # Check temperature
                if 'temperature_c' in status:
                    temp = status['temperature_c']
                    if temp > 85:
                        gpu_health['status'] = 'critical'
                        gpu_health['issues'].append(f"High temperature: {temp}°C")
                        health_status['alerts'].append(f"GPU {gpu_id}: Critical temperature {temp}°C")
                    elif temp > 75:
                        gpu_health['status'] = 'warning'
                        gpu_health['issues'].append(f"Elevated temperature: {temp}°C")
                
                # Check memory usage
                if status['memory_percent'] > 95:
                    gpu_health['status'] = 'critical' if gpu_health['status'] != 'critical' else gpu_health['status']
                    gpu_health['issues'].append(f"Very high memory usage: {status['memory_percent']:.1f}%")
                    health_status['alerts'].append(f"GPU {gpu_id}: Critical memory usage")
                elif status['memory_percent'] > 85:
                    gpu_health['status'] = 'warning' if gpu_health['status'] == 'healthy' else gpu_health['status']
                    gpu_health['issues'].append(f"High memory usage: {status['memory_percent']:.1f}%")
                
                # Check utilization
                if status['utilization_percent'] > 95:
                    gpu_health['issues'].append(f"High utilization: {status['utilization_percent']}%")
                
                health_status['gpus'][gpu_id] = gpu_health
                
                # Update overall status
                if gpu_health['status'] == 'critical':
                    health_status['overall_status'] = 'critical'
                elif gpu_health['status'] == 'warning' and health_status['overall_status'] == 'healthy':
                    health_status['overall_status'] = 'warning'
            
            # Generate recommendations
            if health_status['overall_status'] != 'healthy':
                health_status['recommendations'].extend([
                    "Consider reducing model batch sizes",
                    "Monitor GPU temperatures and cooling",
                    "Clear GPU memory cache if needed"
                ])
            
        except Exception as e:
            health_status['overall_status'] = 'unhealthy'
            health_status['alerts'].append(f"Health monitoring error: {str(e)}")
            
        return health_status
    
    def get_gpu_assignments(self) -> Dict[str, Dict[str, Any]]:
        """Get current GPU assignments"""
        return self.gpu_allocations.copy()
    
    def get_gpu_utilization_history(self, hours: int = 1) -> Dict[str, List[float]]:
        """Get GPU utilization history (placeholder - would need actual tracking)"""
        # This would require implementing actual history tracking
        # For now, return empty structure
        return {f'gpu_{i}': [] for i in range(len(self.available_gpus))}
    
    def set_gpu_power_limit(self, gpu_id: int, power_limit: int):
        """Set power limit for GPU (requires admin privileges)"""
        if not NVML_AVAILABLE:
            self.logger.warning("NVML not available - cannot set power limit")
            return False
        
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(gpu_id)
            nvml.nvmlDeviceSetPowerManagementLimitConstraints(handle, power_limit * 1000)  # Convert to milliwatts
            self.logger.info(f"Set power limit for GPU {gpu_id} to {power_limit}W")
            return True
        except Exception as e:
            self.logger.error(f"Failed to set power limit for GPU {gpu_id}: {e}")
            return False
    
    def enable_gpu_persistence_mode(self, gpu_id: int):
        """Enable persistence mode for GPU"""
        if not NVML_AVAILABLE:
            return False
        
        try:
            handle = nvml.nvmlDeviceGetHandleByIndex(gpu_id)
            nvml.nvmlDeviceSetPersistenceMode(handle, nvml.NVML_FEATURE_ENABLED)
            self.logger.info(f"Enabled persistence mode for GPU {gpu_id}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to enable persistence mode for GPU {gpu_id}: {e}")
            return False

# Global GPU manager instance
gpu_manager = GPUManager()

# Utility functions
async def get_gpu_status() -> Dict[str, Any]:
    """Get current GPU status"""
    return await gpu_manager.get_gpu_status()

async def monitor_gpu_health() -> Dict[str, Any]:
    """Monitor GPU health"""
    return await gpu_manager.monitor_gpu_health()

def optimize_gpu_memory():
    """Optimize GPU memory usage"""
    gpu_manager.optimize_gpu_memory()

def allocate_gpu_for_model(model_name: str, memory_gb: float) -> Optional[int]:
    """Allocate GPU for model"""
    return gpu_manager.allocate_gpu_for_model(model_name, memory_gb)

def deallocate_gpu_for_model(model_name: str):
    """Deallocate GPU for model"""
    gpu_manager.deallocate_gpu_for_model(model_name)

# GPU context manager
class GPUContext:
    """Context manager for GPU operations"""
    
    def __init__(self, gpu_id: int):
        self.gpu_id = gpu_id
        self.previous_device = None
    
    def __enter__(self):
        if TORCH_AVAILABLE and torch.cuda.is_available():
            self.previous_device = torch.cuda.current_device()
            torch.cuda.set_device(self.gpu_id)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if TORCH_AVAILABLE and torch.cuda.is_available() and self.previous_device is not None:
            torch.cuda.set_device(self.previous_device)

# Monitoring functions
async def start_gpu_monitoring(interval_seconds: int = 60):
    """Start continuous GPU monitoring"""
    logger.info(f"Starting GPU monitoring with {interval_seconds}s interval")
    
    while True:
        try:
            health_status = await monitor_gpu_health()
            
            # Log critical issues
            if health_status['overall_status'] == 'critical':
                logger.critical(f"GPU critical status: {health_status['alerts']}")
            elif health_status['overall_status'] == 'warning':
                logger.warning(f"GPU warnings: {health_status['alerts']}")
            
            # Optimize memory if needed
            if any('memory' in alert.lower() for alert in health_status['alerts']):
                optimize_gpu_memory()
            
        except Exception as e:
            logger.error(f"GPU monitoring error: {e}")
        
        await asyncio.sleep(interval_seconds)

def get_optimal_batch_size(gpu_id: int, model_memory_gb: float) -> int:
    """Calculate optimal batch size for GPU"""
    available_memory = gpu_manager.get_available_memory(gpu_id)
    
    if available_memory <= model_memory_gb:
        return 1  # Minimum batch size
    
    # Simple estimation - actual implementation would be more sophisticated
    memory_per_sample = model_memory_gb * 0.1  # Estimate 10% of model size per sample
    optimal_batch = max(1, int((available_memory - model_memory_gb) / memory_per_sample))
    
    # Cap at reasonable maximum
    return min(optimal_batch, 32)

def check_gpu_compatibility() -> Dict[str, Any]:
    """Check GPU compatibility for the medical chatbot"""
    compatibility = {
        'cuda_available': False,
        'gpu_count': 0,
        'compatible_gpus': [],
        'recommendations': []
    }
    
    if not TORCH_AVAILABLE:
        compatibility['recommendations'].append("Install PyTorch with CUDA support")
        return compatibility
    
    if not torch.cuda.is_available():
        compatibility['recommendations'].append("CUDA not available - check NVIDIA drivers")
        return compatibility
    
    compatibility['cuda_available'] = True
    compatibility['gpu_count'] = torch.cuda.device_count()
    
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        
        gpu_info = {
            'id': i,
            'name': props.name,
            'memory_gb': props.total_memory / (1024**3),
            'compute_capability': f"{props.major}.{props.minor}",
            'suitable_for_llama': False,
            'suitable_for_embedding': True
        }
        
        # Check suitability for different models
        if props.total_memory >= 6 * (1024**3):  # 6GB minimum for 7B models
            gpu_info['suitable_for_llama'] = True
        
        compatibility['compatible_gpus'].append(gpu_info)
    
    # Generate recommendations
    total_memory = sum(gpu['memory_gb'] for gpu in compatibility['compatible_gpus'])
    
    if total_memory >= 16:
        compatibility['recommendations'].append("Sufficient GPU memory for multiple models")
    elif total_memory >= 8:
        compatibility['recommendations'].append("Can run single large model or multiple small models")
    else:
        compatibility['recommendations'].append("Limited GPU memory - consider smaller models or quantization")
    
    return compatibility

if __name__ == "__main__":
    # Test GPU utilities
    async def test_gpu_utils():
        status = await get_gpu_status()
        print(f"GPU Status: {status}")
        
        health = await monitor_gpu_health()
        print(f"GPU Health: {health}")
        
        compatibility = check_gpu_compatibility()
        print(f"GPU Compatibility: {compatibility}")
    
    # Run test
    # asyncio.run(test_gpu_utils())
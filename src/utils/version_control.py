"""
Version Control utilities for Medical Chatbot
Handles model versioning, configuration tracking, and rollback capabilities
"""

import json
import hashlib
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum
import semver
import git
from git.exc import GitCommandError

from config import settings
from .logger import get_logger
from .exceptions import ConfigurationError

logger = get_logger(__name__)

class VersionType(str, Enum):
    MAJOR = "major"
    MINOR = "minor" 
    PATCH = "patch"
    PRERELEASE = "prerelease"

class ComponentType(str, Enum):
    MODEL = "model"
    CONFIG = "config"
    DATA = "data"
    API = "api"

@dataclass
class VersionInfo:
    """Version information structure"""
    version: str = "1.0.0"
    component_type: ComponentType = ComponentType.MODEL
    component_name: str = ""
    timestamp: datetime = field(default_factory=datetime.now)
    description: str = ""
    author: str = "system"
    file_hash: str = ""
    file_path: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_version: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'VersionInfo':
        """Create from dictionary"""
        if isinstance(data['timestamp'], str):
            data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        if isinstance(data['component_type'], str):
            data['component_type'] = ComponentType(data['component_type'])
        return cls(**data)

class VersionManager:
    """Manages versioning for models, configurations, and data"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
        
        # Version storage paths
        self.versions_dir = settings.base_dir / "versions"
        self.models_versions_dir = self.versions_dir / "models"
        self.config_versions_dir = self.versions_dir / "configs"
        self.data_versions_dir = self.versions_dir / "data"
        
        # Create directories
        for directory in [self.versions_dir, self.models_versions_dir, 
                         self.config_versions_dir, self.data_versions_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Version registry
        self.registry_file = self.versions_dir / "registry.json"
        self.registry = self._load_registry()
        
        # Git repository for version tracking
        self.git_repo = None
        self._init_git_repo()
        
        self.logger.info("Version manager initialized")
    
    def _init_git_repo(self):
        """Initialize Git repository for version tracking"""
        try:
            git_dir = settings.base_dir / ".git"
            if git_dir.exists():
                self.git_repo = git.Repo(settings.base_dir)
                self.logger.info("Git repository found")
            else:
                # Initialize new repository
                self.git_repo = git.Repo.init(settings.base_dir)
                
                # Create initial .gitignore
                gitignore_content = """
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
.env

# Logs
logs/
*.log

# Models (too large for git)
models/local/
models/fine_tuned/

# Data
datasets/uploads/
datasets/processed/

# API Keys
.env
*.key

# IDE
.vscode/
.idea/
"""
                gitignore_file = settings.base_dir / ".gitignore"
                gitignore_file.write_text(gitignore_content.strip())
                
                # Initial commit
                self.git_repo.index.add([".gitignore", "config/", "src/", "api/"])
                self.git_repo.index.commit("Initial commit - Medical Chatbot setup")
                
                self.logger.info("Git repository initialized")
                
        except Exception as e:
            self.logger.warning(f"Git initialization failed: {e}")
            self.git_repo = None
    
    def _load_registry(self) -> Dict[str, Dict[str, VersionInfo]]:
        """Load version registry from file"""
        try:
            if self.registry_file.exists():
                with open(self.registry_file, 'r') as f:
                    data = json.load(f)
                
                registry = {}
                for component_type, versions in data.items():
                    registry[component_type] = {}
                    for version_id, version_data in versions.items():
                        registry[component_type][version_id] = VersionInfo.from_dict(version_data)
                
                return registry
            else:
                return {component.value: {} for component in ComponentType}
                
        except Exception as e:
            self.logger.error(f"Failed to load version registry: {e}")
            return {component.value: {} for component in ComponentType}
    
    def _save_registry(self):
        """Save version registry to file"""
        try:
            data = {}
            for component_type, versions in self.registry.items():
                data[component_type] = {}
                for version_id, version_info in versions.items():
                    data[component_type][version_id] = version_info.to_dict()
            
            with open(self.registry_file, 'w') as f:
                json.dump(data, f, indent=2, default=str)
                
        except Exception as e:
            self.logger.error(f"Failed to save version registry: {e}")
    
    def calculate_file_hash(self, file_path: Path) -> str:
        """Calculate SHA256 hash of a file"""
        try:
            hash_sha256 = hashlib.sha256()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
            return hash_sha256.hexdigest()
        except Exception as e:
            self.logger.error(f"Failed to calculate file hash: {e}")
            return ""
    
    def generate_version(
        self, 
        component_name: str,
        version_type: VersionType = VersionType.PATCH,
        base_version: Optional[str] = None
    ) -> str:
        """Generate next version number"""
        try:
            if base_version:
                current_version = base_version
            else:
                # Find latest version for this component
                component_versions = []
                for component_type_dict in self.registry.values():
                    for version_info in component_type_dict.values():
                        if version_info.component_name == component_name:
                            component_versions.append(version_info.version)
                
                if component_versions:
                    # Sort versions and get latest
                    component_versions.sort(key=lambda x: semver.VersionInfo.parse(x))
                    current_version = component_versions[-1]
                else:
                    current_version = "0.0.0"
            
            # Parse current version
            version_info = semver.VersionInfo.parse(current_version)
            
            # Generate next version based on type
            if version_type == VersionType.MAJOR:
                next_version = version_info.bump_major()
            elif version_type == VersionType.MINOR:
                next_version = version_info.bump_minor()
            elif version_type == VersionType.PATCH:
                next_version = version_info.bump_patch()
            elif version_type == VersionType.PRERELEASE:
                next_version = version_info.bump_prerelease()
            else:
                next_version = version_info.bump_patch()
            
            return str(next_version)
            
        except Exception as e:
            self.logger.error(f"Failed to generate version: {e}")
            # Fallback to timestamp-based versioning
            return f"1.0.{int(datetime.now().timestamp())}"
    
    def create_version(
        self,
        component_type: ComponentType,
        component_name: str,
        file_path: Path,
        description: str = "",
        author: str = "system",
        version_type: VersionType = VersionType.PATCH,
        metadata: Dict[str, Any] = None
    ) -> VersionInfo:
        """Create a new version of a component"""
        try:
            # Generate version number
            version = self.generate_version(component_name, version_type)
            
            # Calculate file hash
            file_hash = self.calculate_file_hash(file_path) if file_path.exists() else ""
            
            # Create version info
            version_info = VersionInfo(
                version=version,
                component_type=component_type,
                component_name=component_name,
                description=description or f"Version {version} of {component_name}",
                author=author,
                file_hash=file_hash,
                file_path=str(file_path),
                metadata=metadata or {}
            )
            
            # Copy file to versioned storage
            versioned_file_path = self._get_versioned_file_path(version_info)
            if file_path.exists():
                versioned_file_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file_path, versioned_file_path)
                self.logger.info(f"Copied {file_path} to {versioned_file_path}")
            
            # Add to registry
            version_id = f"{component_name}_{version}"
            self.registry[component_type.value][version_id] = version_info
            
            # Save registry
            self._save_registry()
            
            # Git commit if available
            self._git_commit_version(version_info)
            
            self.logger.info(f"Created version {version} for {component_name}")
            return version_info
            
        except Exception as e:
            self.logger.error(f"Failed to create version: {e}")
            raise ConfigurationError(f"Version creation failed: {e}")
    
    def _get_versioned_file_path(self, version_info: VersionInfo) -> Path:
        """Get path for versioned file storage"""
        component_type = version_info.component_type.value
        component_name = version_info.component_name
        version = version_info.version
        
        base_dir_map = {
            ComponentType.MODEL.value: self.models_versions_dir,
            ComponentType.CONFIG.value: self.config_versions_dir,
            ComponentType.DATA.value: self.data_versions_dir,
            ComponentType.API.value: self.versions_dir / "api"
        }
        
        base_dir = base_dir_map.get(component_type, self.versions_dir)
        return base_dir / component_name / f"{component_name}_{version}"
    
    def _git_commit_version(self, version_info: VersionInfo):
        """Commit version to Git repository"""
        if not self.git_repo:
            return
        
        try:
            # Add version registry to git
            self.git_repo.index.add([str(self.registry_file.relative_to(settings.base_dir))])
            
            # Commit with version message
            commit_message = f"{version_info.component_type.value}: {version_info.component_name} v{version_info.version}"
            if version_info.description:
                commit_message += f"\n\n{version_info.description}"
            
            self.git_repo.index.commit(commit_message)
            
            # Create tag
            tag_name = f"{version_info.component_name}-v{version_info.version}"
            self.git_repo.create_tag(tag_name, message=f"Version {version_info.version} of {version_info.component_name}")
            
            self.logger.info(f"Git commit and tag created: {tag_name}")
            
        except GitCommandError as e:
            self.logger.warning(f"Git commit failed: {e}")
        except Exception as e:
            self.logger.error(f"Git operation error: {e}")
    
    def get_version(self, component_name: str, version: str) -> Optional[VersionInfo]:
        """Get specific version information"""
        version_id = f"{component_name}_{version}"
        
        for component_type_dict in self.registry.values():
            if version_id in component_type_dict:
                return component_type_dict[version_id]
        
        return None
    
    def get_latest_version(self, component_name: str) -> Optional[VersionInfo]:
        """Get latest version of a component"""
        component_versions = []
        
        for component_type_dict in self.registry.values():
            for version_info in component_type_dict.values():
                if version_info.component_name == component_name:
                    component_versions.append(version_info)
        
        if not component_versions:
            return None
        
        # Sort by timestamp and return latest
        component_versions.sort(key=lambda x: x.timestamp, reverse=True)
        return component_versions[0]
    
    def list_versions(self, component_name: Optional[str] = None) -> List[VersionInfo]:
        """List all versions, optionally filtered by component name"""
        all_versions = []
        
        for component_type_dict in self.registry.values():
            for version_info in component_type_dict.values():
                if component_name is None or version_info.component_name == component_name:
                    all_versions.append(version_info)
        
        # Sort by timestamp (newest first)
        all_versions.sort(key=lambda x: x.timestamp, reverse=True)
        return all_versions
    
    def rollback_to_version(
        self, 
        component_name: str, 
        target_version: str,
        restore_file: bool = True
    ) -> bool:
        """Rollback to a specific version"""
        try:
            # Find target version
            version_info = self.get_version(component_name, target_version)
            if not version_info:
                raise ConfigurationError(f"Version {target_version} not found for {component_name}")
            
            if restore_file and version_info.file_path:
                # Get versioned file path
                versioned_file_path = self._get_versioned_file_path(version_info)
                
                if versioned_file_path.exists():
                    # Restore file to original location
                    original_path = Path(version_info.file_path)
                    original_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(versioned_file_path, original_path)
                    
                    self.logger.info(f"Restored {component_name} to version {target_version}")
                else:
                    self.logger.warning(f"Versioned file not found: {versioned_file_path}")
                    return False
            
            # Create rollback record
            rollback_info = VersionInfo(
                version=self.generate_version(component_name, VersionType.PATCH),
                component_type=version_info.component_type,
                component_name=component_name,
                description=f"Rollback to version {target_version}",
                author="system",
                file_hash=version_info.file_hash,
                file_path=version_info.file_path,
                metadata={"rollback_to": target_version},
                parent_version=target_version
            )
            
            # Add rollback record to registry
            version_id = f"{component_name}_{rollback_info.version}"
            self.registry[version_info.component_type.value][version_id] = rollback_info
            self._save_registry()
            
            # Git commit rollback
            self._git_commit_version(rollback_info)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Rollback failed: {e}")
            return False
    
    def compare_versions(
        self, 
        component_name: str, 
        version1: str, 
        version2: str
    ) -> Dict[str, Any]:
        """Compare two versions of a component"""
        try:
            v1_info = self.get_version(component_name, version1)
            v2_info = self.get_version(component_name, version2)
            
            if not v1_info or not v2_info:
                raise ConfigurationError("One or both versions not found")
            
            comparison = {
                'component_name': component_name,
                'version1': version1,
                'version2': version2,
                'timestamp_diff': (v2_info.timestamp - v1_info.timestamp).total_seconds(),
                'file_hash_changed': v1_info.file_hash != v2_info.file_hash,
                'description_diff': {
                    'v1': v1_info.description,
                    'v2': v2_info.description
                },
                'metadata_diff': {
                    'added': set(v2_info.metadata.keys()) - set(v1_info.metadata.keys()),
                    'removed': set(v1_info.metadata.keys()) - set(v2_info.metadata.keys()),
                    'changed': {
                        k: {'old': v1_info.metadata[k], 'new': v2_info.metadata[k]}
                        for k in set(v1_info.metadata.keys()) & set(v2_info.metadata.keys())
                        if v1_info.metadata[k] != v2_info.metadata[k]
                    }
                }
            }
            
            return comparison
            
        except Exception as e:
            self.logger.error(f"Version comparison failed: {e}")
            return {}
    
    def cleanup_old_versions(
        self, 
        component_name: str, 
        keep_count: int = 10,
        keep_days: int = 30
    ) -> int:
        """Clean up old versions beyond retention policy"""
        try:
            versions = self.list_versions(component_name)
            
            if len(versions) <= keep_count:
                return 0  # Nothing to clean up
            
            # Keep recent versions and versions within keep_days
            cutoff_date = datetime.now() - timedelta(days=keep_days)
            versions_to_keep = []
            versions_to_delete = []
            
            # Always keep the most recent versions
            versions_to_keep.extend(versions[:keep_count])
            
            # Keep versions within the time window
            for version in versions[keep_count:]:
                if version.timestamp > cutoff_date:
                    versions_to_keep.append(version)
                else:
                    versions_to_delete.append(version)
            
            # Delete old versions
            deleted_count = 0
            for version_info in versions_to_delete:
                try:
                    # Remove versioned file
                    versioned_file_path = self._get_versioned_file_path(version_info)
                    if versioned_file_path.exists():
                        versioned_file_path.unlink()
                    
                    # Remove from registry
                    version_id = f"{version_info.component_name}_{version_info.version}"
                    component_type = version_info.component_type.value
                    if version_id in self.registry[component_type]:
                        del self.registry[component_type][version_id]
                        deleted_count += 1
                
                except Exception as e:
                    self.logger.error(f"Failed to delete version {version_info.version}: {e}")
            
            if deleted_count > 0:
                self._save_registry()
                self.logger.info(f"Cleaned up {deleted_count} old versions of {component_name}")
            
            return deleted_count
            
        except Exception as e:
            self.logger.error(f"Version cleanup failed: {e}")
            return 0
    
    def export_version_history(self, output_file: Path) -> bool:
        """Export version history to file"""
        try:
            export_data = {
                'export_timestamp': datetime.now().isoformat(),
                'registry': {}
            }
            
            for component_type, versions in self.registry.items():
                export_data['registry'][component_type] = {}
                for version_id, version_info in versions.items():
                    export_data['registry'][component_type][version_id] = version_info.to_dict()
            
            with open(output_file, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            self.logger.info(f"Version history exported to {output_file}")
            return True
            
        except Exception as e:
            self.logger.error(f"Version export failed: {e}")
            return False
    
    def get_version_stats(self) -> Dict[str, Any]:
        """Get version statistics"""
        stats = {
            'total_versions': 0,
            'components': {},
            'component_types': {ct.value: 0 for ct in ComponentType},
            'oldest_version': None,
            'newest_version': None
        }
        
        all_versions = self.list_versions()
        stats['total_versions'] = len(all_versions)
        
        if all_versions:
            stats['oldest_version'] = min(all_versions, key=lambda x: x.timestamp).to_dict()
            stats['newest_version'] = max(all_versions, key=lambda x: x.timestamp).to_dict()
        
        # Count by component
        for version_info in all_versions:
            component_name = version_info.component_name
            component_type = version_info.component_type.value
            
            if component_name not in stats['components']:
                stats['components'][component_name] = 0
            stats['components'][component_name] += 1
            stats['component_types'][component_type] += 1
        
        return stats

# Global version manager instance
version_manager = VersionManager()

# Utility functions
def create_model_version(
    model_name: str,
    model_file_path: Path,
    description: str = "",
    version_type: VersionType = VersionType.MINOR
) -> VersionInfo:
    """Create a new model version"""
    return version_manager.create_version(
        ComponentType.MODEL,
        model_name,
        model_file_path,
        description,
        version_type=version_type
    )

def create_config_version(
    config_name: str,
    config_file_path: Path,
    description: str = "",
    version_type: VersionType = VersionType.PATCH
) -> VersionInfo:
    """Create a new configuration version"""
    return version_manager.create_version(
        ComponentType.CONFIG,
        config_name,
        config_file_path,
        description,
        version_type=version_type
    )

def rollback_model(model_name: str, target_version: str) -> bool:
    """Rollback model to specific version"""
    return version_manager.rollback_to_version(model_name, target_version)

def get_latest_model_version(model_name: str) -> Optional[VersionInfo]:
    """Get latest version of a model"""
    return version_manager.get_latest_version(model_name)

def list_model_versions(model_name: str) -> List[VersionInfo]:
    """List all versions of a model"""
    return version_manager.list_versions(model_name)

if __name__ == "__main__":
    # Test version control
    print("Version Manager Test")
    stats = version_manager.get_version_stats()
    print(f"Total versions: {stats['total_versions']}")
    print(f"Components: {list(stats['components'].keys())}")
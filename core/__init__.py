"""Core utilities (typed config, path/device helpers)."""

from core.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    AppConfig,
    PathsConfig,
    cfg_get,
    describe_device,
    ensure_dir,
    load_app_config,
    load_config,
    resolve_device,
    resolve_path,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "PROJECT_ROOT",
    "AppConfig",
    "PathsConfig",
    "cfg_get",
    "describe_device",
    "ensure_dir",
    "load_app_config",
    "load_config",
    "resolve_device",
    "resolve_path",
]

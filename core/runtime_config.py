"""
Shared runtime config overrides.

Both api/routes.py and connectors can import `effective()` to get the
current value of a setting, preferring any in-memory override set via
PATCH /config over the .env-loaded value.
"""
from typing import Any, Dict

from config.settings import settings

_overrides: Dict[str, Any] = {}


def effective(key: str, default: Any = None) -> Any:
    """Return runtime override if set, otherwise fall back to settings."""
    if key in _overrides:
        return _overrides[key]
    return getattr(settings, key, default)


def set_override(key: str, value: Any) -> None:
    _overrides[key] = value


def get_all_overrides() -> Dict[str, Any]:
    return dict(_overrides)

"""
Hierarchical exception architecture for CortexRuntime.
"""

class CortexError(Exception):
    """Base exception for all internal CortexRuntime errors."""


class ConfigurationError(CortexError):
    """Raised when configuration parameters are invalid or unresolvable."""


class ContextOverflowError(CortexError):
    """Raised when prompt context exceeds hardware budget."""


class InferenceEngineError(CortexError):
    """Raised on unrecoverable backend inference transport failures."""


class CircuitBreakerOpenError(InferenceEngineError):
    """Raised when inference backend is temporarily disabled by circuit breaker."""


class AudioPipelineError(CortexError):
    """Raised on audio device, buffer overflow, or synthesis failure."""


class StorageError(CortexError):
    """Raised on persistence engine failure."""

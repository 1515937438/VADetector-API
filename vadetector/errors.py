"""Domain-specific exceptions translated into stable API errors."""


class VADetectorError(RuntimeError):
    """Base class for expected detector failures."""


class ConfigurationError(VADetectorError):
    """Raised when required models, files, or settings are invalid."""


class InvalidMediaError(VADetectorError):
    """Raised when uploaded media cannot be decoded or validated."""


class FeatureExtractionError(VADetectorError):
    """Raised when I3D produces no usable features."""


class CheckpointCompatibilityError(VADetectorError):
    """Raised when a checkpoint cannot be mapped to the current architecture."""

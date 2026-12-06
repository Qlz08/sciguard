"""SciGuard — Auditable multi-agent scientific data analysis, metrology verification, and sandboxed computation."""

from .kernel import DockerSandbox, SciGuardEngine, Settings, ToolGateway

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SciGuardEngine",
    "Settings",
    "ToolGateway",
    "DockerSandbox",
]

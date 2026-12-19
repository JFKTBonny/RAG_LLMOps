"""TechCorp RAG: ingestion, hybrid retrieval, grounded generation and evaluation.

Heavy dependencies (torch, chromadb) are imported lazily, so importing the
package stays fast.
"""

from typing import TYPE_CHECKING

__version__ = "0.2.0"
__all__ = ["RAGPipeline", "Settings", "get_settings"]

if TYPE_CHECKING:
    from .config import Settings, get_settings
    from .pipeline import RAGPipeline


def __getattr__(name: str):
    if name == "RAGPipeline":
        from .pipeline import RAGPipeline

        return RAGPipeline
    if name in ("Settings", "get_settings"):
        from . import config

        return getattr(config, name)
    raise AttributeError(name)

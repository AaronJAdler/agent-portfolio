"""Optional Langfuse tracing. Off unless both Langfuse keys are configured."""

import logging
from typing import Any

from .config import Settings

log = logging.getLogger(__name__)


def build_callbacks(settings: Settings) -> list[Any]:
    """LangChain callbacks that trace every model call, tool call and graph step."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return []
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
    log.info("Langfuse tracing enabled (%s)", settings.langfuse_host)
    return [CallbackHandler(public_key=settings.langfuse_public_key)]

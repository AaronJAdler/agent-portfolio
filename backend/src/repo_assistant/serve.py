"""Start the API:  python -m repo_assistant.serve"""

import asyncio
import logging

import uvicorn

from .api import create_app
from .config import get_settings


def main() -> None:
    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = uvicorn.Config(create_app(), host=settings.host, port=settings.port, log_level="info")
    # Run the server on a selector event loop: psycopg's async driver cannot use
    # the proactor loop that asyncio defaults to on Windows.
    asyncio.run(uvicorn.Server(config).serve(), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    main()

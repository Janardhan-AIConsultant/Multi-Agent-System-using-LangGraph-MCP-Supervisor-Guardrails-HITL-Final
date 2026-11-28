"""Entry point: `uvicorn app:app` in production, `python app.py` for development."""

import uvicorn

from tripmate.api import app

__all__ = ["app"]

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )

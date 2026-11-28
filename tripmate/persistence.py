"""PostgreSQL checkpoint storage, so a paused review can be resumed."""

import os

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row


def get_database_url() -> str:
    """Read DATABASE_URL, requiring SSL unless the URL sets sslmode."""
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


def create_checkpointer() -> PostgresSaver:
    """Connect to PostgreSQL and create the checkpoint tables if needed."""
    connection = psycopg.connect(
        get_database_url(),
        autocommit=True,
        row_factory=dict_row,
    )
    checkpointer = PostgresSaver(connection)
    checkpointer.setup()
    return checkpointer

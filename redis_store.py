import os

import redis
from dotenv import load_dotenv

load_dotenv()

_client = None


def get_redis_client():
    """Shared Redis client. Short-term memory now lives in the LangGraph
    checkpointer; Redis is used for long-term memory and per-user docs."""

    global _client

    if _client is None:
        _client = redis.from_url(os.getenv("REDIS_URL"), decode_responses=True)

    return _client

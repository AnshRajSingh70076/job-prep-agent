"""
Per-user documents.

Each user gets their own folder and their own records:

  data/users/user_<id>/resume.pdf     copy of the resume
  data/users/user_<id>/jd.pdf         copy of the job description
  vectorstore/resume_<id>/            FAISS index of that user's resume
  Redis hash user:<id>:docs           resume_path, jd_path, jd_analysis (cache)
"""

import os
import shutil

from redis_store import get_redis_client
from ingestion import ingest_resume


DATA_DIR = os.path.join("data", "users")


def _docs_key(user_id: int) -> str:
    return f"user:{user_id}:docs"


def get_user_docs(user_id: int) -> dict:
    return get_redis_client().hgetall(_docs_key(user_id))


def _copy_into_user_folder(user_id: int, src: str, name: str) -> str:
    folder = os.path.join(DATA_DIR, f"user_{user_id}")
    os.makedirs(folder, exist_ok=True)

    dest = os.path.join(folder, name + os.path.splitext(src)[1].lower())

    if os.path.abspath(src) != os.path.abspath(dest):
        shutil.copy2(src, dest)

    return dest


def register_user_docs(user_id: int, resume_path: str = None, jd_path: str = None):
    """Save and index whichever documents are given (either can be None)."""

    client = get_redis_client()
    key = _docs_key(user_id)

    if resume_path:
        dest = _copy_into_user_folder(user_id, resume_path, "resume")
        ingest_resume(user_id, dest)  # builds vectorstore/resume_<id>
        client.hset(key, "resume_path", dest)

    if jd_path:
        dest = _copy_into_user_folder(user_id, jd_path, "jd")
        client.hset(key, "jd_path", dest)
        client.hdel(key, "jd_analysis", "jd_text")  # cached copies are now stale

"""
Long-term memory, split into three kinds:

  FACTUAL   - structured user profile (key -> value), Redis hash.
              Exact lookups, upserted so facts never duplicate/contradict.
  EPISODIC  - one timestamped summary per past session, Redis list (capped).
              Answers "what happened last time?"
  SEMANTIC  - free-text insights + episode summaries embedded in a per-user
              FAISS index. Answers "what do I know that is *relevant* to this?"

Short-term memory (the running chat) stays in redis_store.py.
"""

import json
import os
import re
from datetime import datetime, timezone

from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from redis_store import get_redis_client


EPISODE_LIMIT = 50
VECTOR_DIR = "vectorstore"

_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
_embeddings = None


def _emb():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _embeddings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ==================================================
# FACTUAL MEMORY  (Redis hash: memory:<uid>:profile)
# ==================================================
# NOTE: new key name on purpose. The old list at memory:<uid>:facts has a
# different Redis type and would raise WRONGTYPE if reused.

def _profile_key(user_id: int) -> str:
    return f"memory:{user_id}:profile"


def save_fact(user_id: int, key: str, value: str):
    """Upsert one fact, e.g. save_fact(1, 'target_role', 'Data Scientist')."""
    key = re.sub(r"\W+", "_", key.strip().lower()).strip("_")
    value = value.strip()

    if not key or not value:
        return None

    get_redis_client().hset(_profile_key(user_id), key, value)
    return key


def get_facts(user_id: int) -> dict:
    return get_redis_client().hgetall(_profile_key(user_id))


def delete_fact(user_id: int, key: str):
    get_redis_client().hdel(_profile_key(user_id), key)


# ==================================================
# SEMANTIC MEMORY  (FAISS: vectorstore/memory_<uid>)
# ==================================================
# The MCP server and main.py are separate processes and both touch this
# index, so the cache is invalidated whenever the file's mtime changes.

_sem_cache = {}  # user_id -> (mtime, store)


def _sem_path(user_id: int) -> str:
    return os.path.join(VECTOR_DIR, f"memory_{user_id}")


def _sem_index_file(user_id: int) -> str:
    return os.path.join(_sem_path(user_id), "index.faiss")


def _sem_load(user_id: int):
    index_file = _sem_index_file(user_id)

    if not os.path.exists(index_file):
        return None

    mtime = os.path.getmtime(index_file)
    cached = _sem_cache.get(user_id)

    if cached and cached[0] == mtime:
        return cached[1]

    store = FAISS.load_local(
        _sem_path(user_id),
        _emb(),
        allow_dangerous_deserialization=True
    )
    _sem_cache[user_id] = (mtime, store)
    return store


def add_semantic(user_id: int, text: str, kind: str = "note"):
    text = text.strip()

    if not text:
        return

    metadata = {"kind": kind, "ts": _now()}
    store = _sem_load(user_id)

    if store is None:
        store = FAISS.from_texts([text], _emb(), metadatas=[metadata])
    else:
        # cheap exact-duplicate guard
        nearest = store.similarity_search(text, k=1)
        if nearest and nearest[0].page_content == text:
            return
        store.add_texts([text], metadatas=[metadata])

    os.makedirs(VECTOR_DIR, exist_ok=True)
    store.save_local(_sem_path(user_id))
    _sem_cache[user_id] = (os.path.getmtime(_sem_index_file(user_id)), store)


def search_semantic(user_id: int, query: str, k: int = 3) -> list:
    store = _sem_load(user_id)

    if store is None or not query.strip():
        return []

    docs = store.similarity_search(query, k=k)
    return [f"({d.metadata.get('kind', 'note')}) {d.page_content}" for d in docs]


# ==================================================
# EPISODIC MEMORY  (Redis list: memory:<uid>:episodes)
# ==================================================

def _episodes_key(user_id: int) -> str:
    return f"memory:{user_id}:episodes"


def add_episode(user_id: int, summary: str, topics=None, feedback: str = ""):
    summary = summary.strip()

    if not summary:
        return None

    episode = {
        "ts": _now(),
        "summary": summary,
        "topics": topics or [],
        "feedback": feedback.strip(),
    }

    client = get_redis_client()
    key = _episodes_key(user_id)
    client.rpush(key, json.dumps(episode))
    client.ltrim(key, -EPISODE_LIMIT, -1)

    # also embed it so it can be found by meaning later
    add_semantic(user_id, f"[{episode['ts'][:10]}] {summary}", kind="episode")

    return episode


def get_recent_episodes(user_id: int, n: int = 3) -> list:
    raw = get_redis_client().lrange(_episodes_key(user_id), -n, -1)
    return [json.loads(item) for item in raw]


# ==================================================
# CONTEXT BUILDER (injected into the system prompt every turn)
# ==================================================

def build_memory_context(user_id: int, query: str = "") -> str:
    parts = []

    facts = get_facts(user_id)
    if facts:
        lines = "\n".join(f"- {k}: {v}" for k, v in facts.items())
        parts.append(f"KNOWN FACTS ABOUT THE USER:\n{lines}")

    episodes = get_recent_episodes(user_id, n=3)
    if episodes:
        lines = "\n".join(
            f"- {e['ts'][:10]}: {e['summary']}"
            + (f" (feedback: {e['feedback']})" if e.get("feedback") else "")
            for e in episodes
        )
        parts.append(f"RECENT SESSIONS:\n{lines}")

    related = search_semantic(user_id, query, k=3)
    if related:
        lines = "\n".join(f"- {r}" for r in related)
        parts.append(f"MEMORIES RELEVANT TO THE CURRENT MESSAGE:\n{lines}")

    if not parts:
        return "MEMORY: nothing stored about this user yet."

    return (
        "MEMORY (background context; use it naturally, don't recite it):\n\n"
        + "\n\n".join(parts)
    )


# ==================================================
# END-OF-SESSION CONSOLIDATION
# ==================================================

def _parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")

    if start == -1 or end == -1:
        return {}

    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}


def end_session(user_id: int, messages: list):
    """
    messages: [{"role": "human"|"ai", "content": str}, ...] for THIS session.
    One LLM call extracts all three memory types.
    """

    transcript = "\n".join(
        f"{m['role']}: {m['content']}" for m in messages if m.get("content")
    )

    if not transcript.strip():
        return

    existing = json.dumps(get_facts(user_id))

    prompt = f"""
You maintain long-term memory for a job-interview prep assistant.
Read the conversation and return ONLY a JSON object with this shape:

{{
  "facts": {{"snake_case_key": "value"}},
  "episode": {{
    "summary": "2-3 sentences: what was practiced/discussed and how it went",
    "topics": ["short", "topic", "tags"],
    "feedback": "one sentence on strengths/weaknesses shown, or empty string"
  }},
  "notes": ["self-contained insight worth recalling later by meaning"]
}}

Rules:
- "facts": stable profile data only (target_role, experience_level,
  weak_areas, preferred_style, interview_date ...). Reuse an existing key
  to update it. Max 5. Empty object if none.
- "notes": max 3. Skip anything already in the resume/JD or trivial.
- If the conversation has nothing worth remembering, return
  {{"facts": {{}}, "episode": {{}}, "notes": []}}.

EXISTING FACTS: {existing}

CONVERSATION:
{transcript}
"""

    data = _parse_json(_llm.invoke(prompt).content)

    for key, value in (data.get("facts") or {}).items():
        save_fact(user_id, str(key), str(value))

    episode = data.get("episode") or {}
    if episode.get("summary"):
        add_episode(
            user_id,
            episode["summary"],
            topics=episode.get("topics"),
            feedback=episode.get("feedback", ""),
        )

    for note in data.get("notes") or []:
        add_semantic(user_id, str(note), kind="note")

import os

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from mcp.server.fastmcp import FastMCP
from langchain_community.document_loaders import PyPDFLoader

import memory
from redis_store import get_redis_client


mcp = FastMCP("Job-Prep-Tools")


def _uid() -> int:
    """
    The user id is passed to this process by agent.py via the USER_ID env var,
    so the LLM never has to (and can't) choose which user's data to touch.
    """
    return int(os.environ["USER_ID"])


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

_resume_db_cache = {}


def _get_resume_db(user_id: int):

    if user_id not in _resume_db_cache:
        _resume_db_cache[user_id] = FAISS.load_local(
            f"vectorstore/resume_{user_id}",
            embeddings,
            allow_dangerous_deserialization=True
        )

    return _resume_db_cache[user_id]


# --------------------------------------------------
# Resume + JD tools
# --------------------------------------------------

try:
    _get_resume_db(int(os.environ["USER_ID"]))
except Exception as exc:  # index missing, etc. - tool will report it later
    print(f"[mcp_server] resume index not preloaded: {exc}", file=__import__("sys").stderr)


@mcp.tool()
def search_resume(query: str) -> str:
    """
    Search the user's resume for skills, projects, education,
    experience, or achievements relevant to the query.
    """

    documents = _get_resume_db(_uid()).similarity_search(query, k=5)

    if not documents:
        return "No relevant information found in the resume."

    return "\n\n".join(d.page_content for d in documents)


@mcp.tool()
def analyze_jd() -> str:
    """
    Return the text of the user's uploaded job description so it can be
    analysed (role, required/preferred skills, responsibilities, experience,
    keywords) or compared against the resume.
    """

    client = get_redis_client()
    docs_key = f"user:{_uid()}:docs"

    cached = client.hget(docs_key, "jd_text")
    if cached:
        return cached

    jd_path = client.hget(docs_key, "jd_path")

    if not jd_path or not os.path.isfile(jd_path):
        return "No job description has been uploaded for this user."

    documents = PyPDFLoader(jd_path).load()
    jd_text = "\n\n".join(d.page_content for d in documents)

    # keep the request small (Groq free tier has tight tokens-per-minute limits)
    jd_text = jd_text[:8000]

    client.hset(docs_key, "jd_text", jd_text)

    return jd_text


# --------------------------------------------------
# Memory tools
# --------------------------------------------------

@mcp.tool()
def save_fact(key: str, value: str) -> str:
    """
    Save or update a STABLE fact about the user in their profile.
    Use a short snake_case key, e.g. target_role, experience_level,
    weak_areas, interview_date, preferred_style. Saving the same key
    again overwrites the old value.
    """

    saved = memory.save_fact(_uid(), key, value)

    if not saved:
        return "Nothing saved (empty key or value)."

    return f"Profile updated: {saved} = {value}"


@mcp.tool()
def save_note(note: str) -> str:
    """
    Save a free-text insight worth recalling later by meaning, e.g.
    'Struggles to explain the bias-variance tradeoff concisely'.
    Use for feedback, observations, and lessons that aren't a simple
    key/value fact. Write one short, self-contained sentence.
    """

    memory.add_semantic(_uid(), note, kind="note")

    return f"Noted: {note}"


@mcp.tool()
def search_memory(query: str) -> str:
    """
    Search past notes and past session summaries by meaning.
    Use when the user refers to something from before ("like last time",
    "that SQL question") or you need history on a specific topic.
    """

    results = memory.search_semantic(_uid(), query, k=4)

    if not results:
        return "No relevant memories found."

    return "\n".join(f"- {r}" for r in results)


@mcp.tool()
def get_profile() -> str:
    """
    Return everything stored in the user's profile (factual memory).
    """

    facts = memory.get_facts(_uid())

    if not facts:
        return "The profile is empty."

    return "\n".join(f"- {k}: {v}" for k, v in facts.items())


if __name__ == "__main__":
    mcp.run()

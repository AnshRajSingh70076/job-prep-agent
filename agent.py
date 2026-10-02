import os
import sys
from contextlib import asynccontextmanager
from typing import Annotated, TypedDict
from langchain_core.messages import trim_messages
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from memory import build_memory_context


# How many recent messages the LLM sees. The checkpointer stores the FULL
# history on disk; this only limits what is sent to the model each turn.
SHORT_TERM_WINDOW = 20


class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: int


BASE_PROMPT = """
You are a job application and interview preparation agent.

TOOLS
- search_resume(query): facts from the user's resume.
- analyze_jd(): analysis of the user's job description.
- save_fact(key, value): store/update a STABLE profile fact
  (target_role, experience_level, weak_areas, interview_date...).
- save_note(note): store a free-text insight or feedback worth
  recalling later (one short, self-contained sentence).
- search_memory(query): look up older notes and past sessions by meaning.
- get_profile(): list everything in the user's profile.

DOCUMENTS
- The user's resume and job description are ALREADY uploaded and indexed
  before the chat starts. NEVER ask the user to upload or attach anything.
- Whenever the user mentions their resume, CV, skills, projects or
  experience, call search_resume first. For a general "read/review my
  resume" request, call search_resume several times with different queries
  (e.g. "skills", "projects", "work experience", "education") and combine
  the results.
- Whenever the job description or the target role is relevant, call analyze_jd.

MEMORY RULES
- The MEMORY block below is already loaded for you. Use it to personalise
  answers (e.g. focus on known weak areas, refer back to earlier sessions),
  but don't recite it.
- Call save_fact when the user states something stable about themselves.
- Call save_note when you notice a useful insight or give feedback.
- Call search_memory only if the user refers to the past and the MEMORY
  block doesn't cover it.

Do not invent information about the user's resume.
After receiving tool results, answer the user's question clearly.
"""


@asynccontextmanager
async def create_app(user_id: int, checkpointer):

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.2,
        reasoning_effort="low",   # much less hidden "thinking" time
        timeout=60,               # fail visibly instead of hanging
        max_retries=2,
    )

    client = MultiServerMCPClient(
        {
            "job_tools": {
                "command": sys.executable,
                "args": [
                    os.path.join(
                        os.path.dirname(os.path.abspath(__file__)),
                        "mcp_server.py"
                    )
                ],
                "transport": "stdio",
                # the MCP server reads USER_ID, so every tool is scoped to this user
                "env": {**os.environ, "USER_ID": str(user_id)},
            }
        }
    )

    # ONE persistent MCP session = the tool server starts once and stays alive.
    # (client.get_tools() would spawn a brand-new server process on EVERY tool
    # call, re-loading torch + the embedding model each time: ~20s per call.)
    async with client.session("job_tools") as session:
        tools = await load_mcp_tools(session)
        llm_with_tools = llm.bind_tools(tools)

        def agent(state: State):

            recent = trim_messages(
                state["messages"],
                strategy="last",
                token_counter=len,          # count messages, not tokens
                max_tokens=SHORT_TERM_WINDOW,
                start_on="human",           # never start mid tool-call
                include_system=False,
            )

            last_user_text = next(
                (m.content for m in reversed(recent) if m.type == "human"),
                ""
            )

            memory_context = build_memory_context(state["user_id"], last_user_text)

            messages = [
                {"role": "system", "content": BASE_PROMPT + "\n\n" + memory_context}
            ] + recent

            return {"messages": [llm_with_tools.invoke(messages)]}

        def should_continue(state: State):
            return "tools" if state["messages"][-1].tool_calls else END

        graph = StateGraph(State)

        graph.add_node("agent", agent)
        graph.add_node("tools", ToolNode(tools))

        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent", should_continue, {"tools": "tools", END: END}
        )
        graph.add_edge("tools", "agent")

        # short-term memory = checkpointer, keyed by thread_id (one per user)
        yield graph.compile(checkpointer=checkpointer)

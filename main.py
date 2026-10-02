import os

# Model is already downloaded, so skip HuggingFace's per-load network checks
# (~25 HTTP requests, several seconds each time). The MCP subprocess inherits
# this. Remove this line if you ever switch to a model you haven't downloaded yet.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import asyncio
import time

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent import create_app
from memory import end_session
from users import get_user_docs, register_user_docs


CHECKPOINT_DB = "checkpoints.db"


def ask_path(label: str, current: str = None):
    """
    Ask for a file path. If `current` is set, pressing Enter keeps it
    (returns None = "no change"). Handles Windows drag-and-drop quotes.
    """

    while True:

        hint = f" [Enter = keep {current}]" if current else ""
        raw = input(f"Path to {label} PDF{hint}: ").strip().strip('"').strip("'")

        if not raw:
            if current:
                return None
            print("A path is required.")
            continue

        if os.path.isfile(raw):
            return raw

        print(f"File not found: {raw}")


def setup_user_docs(user_id: int):

    docs = get_user_docs(user_id)

    if docs.get("resume_path") and docs.get("jd_path"):

        print(f"\nResume: {docs['resume_path']}")
        print(f"JD:     {docs['jd_path']}")

        if input("Update resume/JD? (y/N): ").strip().lower() != "y":
            return

    else:
        print("\nFirst time for this user (or documents missing). Please add them.")

    resume = ask_path("resume", docs.get("resume_path"))
    jd = ask_path("job description", docs.get("jd_path"))

    if resume or jd:
        print("\nSaving and indexing documents...")
        register_user_docs(user_id, resume_path=resume, jd_path=jd)


async def main():

    user_id = int(input("Enter your user ID: "))

    setup_user_docs(user_id)

    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB) as checkpointer, \
            create_app(user_id, checkpointer) as app:

        # one thread per user => each user has their own short-term memory
        config = {"configurable": {"thread_id": f"user_{user_id}"}}

        state = await app.aget_state(config)
        previous = state.values.get("messages", []) if state.values else []

        if previous:
            print(f"\nResumed previous conversation ({len(previous)} messages).")

        # only THIS run's turns, used for long-term consolidation at the end
        session_messages = []

        while True:

            question = input("\nYou: ")

            if question.lower() in ["exit", "quit"]:
                break

            started = time.time()
            print("  [thinking...]")
            answer = ""

            async for update in app.astream(
                {
                    "messages": [HumanMessage(content=question)],
                    "user_id": user_id,
                },
                config,
                stream_mode="updates",
            ):
                for node, data in update.items():
                    for msg in (data or {}).get("messages", []):

                        t = f"{time.time() - started:.0f}s"

                        if node == "agent" and getattr(msg, "tool_calls", None):
                            for call in msg.tool_calls:
                                print(f"  [{t}] calling tool: {call['name']} {call['args']}")
                        elif node == "agent":
                            answer = msg.content
                        elif node == "tools":
                            print(f"  [{t}] tool finished: {msg.name}")

            print(f"  [done in {time.time() - started:.0f}s]")

            session_messages.append({"role": "human", "content": question})
            session_messages.append({"role": "ai", "content": answer})

            print("\nAgent:")
            print(answer)

    # LONG-TERM memory (Redis + FAISS): facts, episode summary, notes
    end_session(user_id, session_messages)

    print("\nSession ended. Long-term memory updated.")


if __name__ == "__main__":
    asyncio.run(main())

# Job Prep Agent

A command-line agent that helps you prepare for a job. It reads your resume and the job description you're targeting, answers questions about them, runs mock interviews, and remembers you between sessions.

I built it step by step: a plain RAG over my resume first, then tools, then an MCP server, then a round of latency fixes, and finally memory. The architecture below reflects where it ended up.

Stack: LangGraph, Groq (gpt-oss-20b), MCP (FastMCP), FAISS, Redis, SQLite.

---

## What it does

- Searches your resume semantically (FAISS with MiniLM embeddings)
- Reads the job description and compares it against your resume
- Exposes its tools through a separate MCP server, scoped to one user per process
- Keeps three kinds of long-term memory: factual, episodic and semantic
- Saves the full chat to SQLite and picks it up again on restart
- Supports multiple users; every piece of data is separated by user ID

---

## How it was built

```mermaid
flowchart LR
    A["1. Simple RAG<br/>resume + FAISS"] --> B["2. Tools<br/>search_resume, analyze_jd"]
    B --> C["3. MCP server<br/>tools in own process"]
    C --> D["4. Latency work<br/>persistent session,<br/>preloaded index"]
    D --> E["5. Memory<br/>checkpointer +<br/>long-term memory"]
```

| Stage | What changed | Why |
|---|---|---|
| RAG | Resume chunked and embedded into FAISS | Ground answers in the real resume |
| Tools | Retrieval became tools the LLM chooses to call | The agent decides when to look things up |
| MCP | Tools moved into a FastMCP stdio server | Clean separation and a reusable tool layer |
| Latency | One long-lived MCP session, offline HF, preloaded index | Cut about 20s per tool call to near-instant |
| Memory | SQLite checkpointer plus Redis and FAISS long-term memory | The agent remembers users between sessions |

---

## Architecture

```mermaid
flowchart TB
    User(["User (CLI)"])

    subgraph Main["main.py: entry point"]
        Setup["Doc setup<br/>(resume + JD paths)"]
        Loop["Chat loop<br/>(streams updates)"]
        EndS["end_session()<br/>consolidation"]
    end

    subgraph Agent["agent.py: LangGraph app"]
        Trim["trim_messages<br/>(last 20)"]
        Ctx["build_memory_context()"]
        LLM["ChatGroq<br/>gpt-oss-20b + tools"]
        ToolNode["ToolNode"]
    end

    subgraph MCP["mcp_server.py: MCP server (stdio, persistent)"]
        T1["search_resume"]
        T2["analyze_jd"]
        T3["save_fact"]
        T4["save_note"]
        T5["search_memory"]
        T6["get_profile"]
    end

    subgraph Storage["Storage"]
        SQLite[("SQLite<br/>checkpoints.db<br/>short-term")]
        Redis[("Redis<br/>profile, episodes,<br/>doc paths, JD cache")]
        FaissR[("FAISS<br/>resume_&lt;id&gt;")]
        FaissM[("FAISS<br/>memory_&lt;id&gt;")]
    end

    User <--> Loop
    Setup -->|"users.py + ingestion.py"| FaissR
    Setup --> Redis
    Loop --> Agent
    Agent <-->|checkpointer| SQLite
    Trim --> Ctx --> LLM
    LLM -->|tool calls| ToolNode
    ToolNode <-->|"MCP session"| MCP
    Ctx --> Redis
    Ctx --> FaissM
    T1 --> FaissR
    T2 --> Redis
    T3 --> Redis
    T4 --> FaissM
    T5 --> FaissM
    T6 --> Redis
    Loop --> EndS
    EndS --> Redis
    EndS --> FaissM
```

---

## Graph flow

The agent is a standard loop: think, call tools if needed, think again, answer.

```mermaid
flowchart LR
    S((START)) --> AG["agent<br/>trim history +<br/>inject memory +<br/>call LLM"]
    AG -->|"has tool_calls"| TL["tools<br/>(MCP ToolNode)"]
    TL --> AG
    AG -->|"no tool_calls"| E((END))
```

---

## One turn, step by step

```mermaid
sequenceDiagram
    actor U as User
    participant M as main.py
    participant G as LangGraph
    participant CP as SQLite checkpointer
    participant Mem as Memory (Redis + FAISS)
    participant L as Groq LLM
    participant T as MCP tools

    U->>M: "How well does my resume fit this role?"
    M->>G: astream(message, thread_id=user_N)
    G->>CP: load saved history
    G->>Mem: build_memory_context(query)
    Mem-->>G: facts + recent sessions + relevant notes
    G->>L: system prompt + memory + last 20 messages
    L-->>G: tool_calls [search_resume, analyze_jd]
    G->>T: run tools (same persistent session)
    T-->>G: resume chunks + JD text
    G->>L: messages + tool results
    L-->>G: final answer
    G->>CP: save new messages
    G-->>M: stream updates
    M-->>U: answer
```

---

## Memory

```mermaid
flowchart TB
    subgraph ST["Short-term memory"]
        CP["LangGraph checkpointer<br/>SQLite, thread = user_&lt;id&gt;<br/>full history on disk,<br/>LLM sees last 20 msgs"]
    end

    subgraph LT["Long-term memory"]
        F["FACTUAL<br/>Redis hash<br/>target_role, weak_areas...<br/>upsert, no duplicates"]
        E["EPISODIC<br/>Redis list (last 50)<br/>one summary per session"]
        S["SEMANTIC<br/>FAISS per user<br/>notes + episode summaries<br/>retrieved by meaning"]
    end

    Turn["Every turn"] -->|"inject into system prompt"| F
    Turn --> E
    Turn --> S

    Tools["Agent tools<br/>save_fact / save_note"] -->|"during chat"| F
    Tools --> S

    End["Session end<br/>1 LLM call"] -->|"extract facts"| F
    End -->|"summarise"| E
    End -->|"insights"| S
    E -.->|"also embedded"| S
```

| Type | Question it answers | Storage | Example |
|---|---|---|---|
| Short-term | What did we just say? | SQLite checkpointer | Current conversation |
| Factual | Who is this user? | Redis hash | `target_role: Data Scientist` |
| Episodic | What happened last time? | Redis list | "Practiced SQL joins, struggled with window functions" |
| Semantic | What do I know that's relevant? | FAISS | "Struggles to explain bias-variance concisely" |

Every turn, the known facts, the last three sessions and the top three relevant memories are added to the system prompt. When you exit, one LLM call reads the session and extracts new facts, an episode summary and notes.

---

## Latency fixes

| Problem | Fix |
|---|---|
| `client.get_tools()` started a new MCP process on every call, reloading torch and the embedding model (about 20s) | One persistent `client.session()` for the whole run |
| HuggingFace made around 25 network checks on every model load | `HF_HUB_OFFLINE=1` |
| The first search paid the index-load cost | Resume index preloaded when the MCP server starts |
| Long hidden reasoning from the LLM | `reasoning_effort="low"` |
| Memory index reloaded on every access | mtime-based cache for the semantic index |
| Large prompts hitting token limits | History trimmed to 20 messages, JD capped at 8000 characters and cached |

---

## Getting started

You need Python 3.10+, a [Groq API key](https://console.groq.com), and a Redis instance (local or something like Redis Cloud's free tier; plain Redis is enough).

```bash
git clone https://github.com/<your-username>/job-prep-agent.git
cd job-prep-agent

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env            # then fill in GROQ_API_KEY and REDIS_URL
python main.py
```

On the first run for a user ID you'll be asked for the resume PDF and the job description PDF. On later runs, press Enter to keep them or type `y` to update. Type `exit` or `quit` to end the session, which is also what saves long-term memory.

Some things to try:

- "Review my resume."
- "What skills am I missing for this job?"
- "Give me 5 mock interview questions for this role."
- "My interview is on 20 March, remember that."
- "Like last time, quiz me on my weak areas."

---

### Run with Docker

You need Docker Desktop and a Groq API key. The compose file starts the app and Redis together.

```bash
cp .env.example .env            # then fill in your keys
mkdir -p data vectorstore       # if they don't exist yet
# create an empty checkpoints.db file if it doesn't exist yet
docker compose run --rm app
```

Or skip the build and pull the published image first:

```bash
docker pull rajs1661/job-prep-agent:latest
docker compose run --rm app
```

Your `.env`, `data/`, `vectorstore/` and `checkpoints.db` stay on your machine. They are mounted into the container, not copied into the image. The first time you run it, enter `/app/data/resume.pdf` and `/app/data/jd.pdf` at the prompts, after copying those files into `data/`.

---

## Where data lives

| What | Where |
|---|---|
| Resume and JD copies | `data/users/user_<id>/` |
| Resume vector index | `vectorstore/resume_<id>/` |
| Doc paths and cached JD text | Redis hash `user:<id>:docs` |
| Short-term memory | `checkpoints.db`, thread `user_<id>` |
| Factual memory | Redis hash `memory:<id>:profile` |
| Episodic memory | Redis list `memory:<id>:episodes` |
| Semantic memory | `vectorstore/memory_<id>/` |

## Project structure

```
job-prep-agent/
├── main.py          # entry point: user ID, docs, chat loop, session consolidation
├── agent.py         # LangGraph graph, memory injection, MCP client
├── mcp_server.py    # MCP tools (resume, JD, memory)
├── memory.py        # factual / episodic / semantic memory
├── users.py         # per-user document storage and indexing
├── ingestion.py     # builds the resume FAISS index
├── redis_store.py   # shared Redis client
├── check.py         # debug helper: print checkpoints.db rows
├── requirements.txt
├── .env.example
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
└── .gitignore
```

---

## Design decisions

- **User isolation:** `USER_ID` is passed to the MCP process as an environment variable, so the LLM can't choose whose data a tool touches.
- **SQLite for the checkpointer:** it works on any Redis plan. `AsyncRedisSaver` would need Redis Stack (RedisJSON and RediSearch).
- **Upserted facts:** writing the same key overwrites it, so the profile never contradicts itself.
- **Consolidation at session end:** one LLM call extracts everything, which keeps the per-turn cost low.

## Known limitations

- CLI only for now.
- Long-term memory is only saved on a clean `exit` or `quit`. Closing the terminal skips it.
- Local FAISS files are loaded with `allow_dangerous_deserialization=True`, so only load indexes you created yourself.
- Groq's free tier has tight rate limits.

## Roadmap

- FastAPI backend and a React frontend (later)
- Resume vs JD scoring with structured output
- Mock interview mode with scored answers
- Save memory on an interval, not only at exit

# RAG vs Agentic RAG — Python Demo

A minimal, runnable comparison of two AI retrieval patterns using the same Acme Corp domain.

## What is RAG?

**RAG (Retrieval-Augmented Generation)** retrieves relevant documents and feeds them as context to an LLM to answer a question. Simple and direct.

**Flow:** User Question → Find Similar Docs → Send Docs + Question to LLM → Answer

## What is Agentic RAG?

**Agentic RAG** lets an LLM decide which tool to use (RAG retriever, calculator, web search, etc.) and orchestrates multiple tools before synthesizing a final answer. More flexible.

**Flow:** User Question → LLM Decides Tool → Run Tool → Send Result Back to LLM → Answer

---

## Quick Start

### 1. Clone & Install

```bash
git clone <repo-url>
cd artificalintelligence-rag
pip install -r requirements.txt
```

### 2. Set Up API Key (Optional for Demo)

Copy the example env file:
```bash
copy .env.example .env
```

Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=sk-...
```

**Note:** If you don't have an API key or want to test offline, use mock mode (see below).

### 3. Build the Vector Index

This creates embeddings for the sample documents.

**With OpenAI embeddings (requires API key):**
```bash
python rag_demo/build_index.py
```

**With mock embeddings (offline, no API key needed):**
```bash
# PowerShell
$env:MOCK_EMBED = '1'
python rag_demo/build_index.py

# Command Prompt or bash
set MOCK_EMBED=1
python rag_demo/build_index.py
```

This creates `data/vectors.json`.

### 4. Run RAG Query

Ask a question and get an answer using RAG.

**With real LLM (requires API key):**
```bash
python rag_demo/rag_query.py "How do I contact Acme support?"
```

**With mock LLM (offline, no API key):**
```bash
# PowerShell
$env:MOCK_EMBED = '1'
$env:MOCK_LLM = '1'
python rag_demo/rag_query.py "How do I contact Acme support?"

# Command Prompt or bash
set MOCK_EMBED=1
set MOCK_LLM=1
python rag_demo/rag_query.py "How do I contact Acme support?"
```

### 5. Run Agentic RAG

Let an agent decide which tool to use.

**With real LLM (requires API key):**
```bash
python agentic_rag/run_agent.py "What are Acme widget features?"
```

**With mock LLM (offline, no API key):**
```bash
# PowerShell
$env:MOCK_EMBED = '1'
$env:MOCK_LLM = '1'
python agentic_rag/run_agent.py "What are Acme widget features?"

# Command Prompt or bash
set MOCK_EMBED=1
set MOCK_LLM=1
python agentic_rag/run_agent.py "What are Acme widget features?"
```

---

## Architecture

### RAG Flow

```
Question → Embed Query → Find Top-K Docs → Pass to LLM → Answer
```

### Agentic RAG Flow

```
Question → Agent Decides Tool → Run Tool → Agent Synthesizes Answer → Answer
```

---

## Project Structure

```
artificalintelligence-rag/
├── requirements.txt           # Python dependencies
├── .env.example               # API key template
├── data/
│   ├── docs/                  # Sample documents (Acme Corp info)
│   └── vectors.json           # Built embeddings (created by build_index.py)
├── rag_demo/
│   ├── retriever.py           # Embedding and retrieval logic
│   ├── build_index.py         # Build vectors.json
│   └── rag_query.py           # Query interface
└── agentic_rag/
    ├── agent.py               # SimpleAgent class (decides tools, runs them, synthesizes)
    └── run_agent.py           # Agent query interface
```

---

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `OPENAI_API_KEY` | (none) | Your OpenAI API key |
| `OPENAI_EMBED_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-3.5-turbo` | Chat model |
| `MOCK_EMBED` | `0` | Set to `1` to use mock embeddings (no API calls) |
| `MOCK_LLM` | `0` | Set to `1` to use mock LLM (no API calls) |

---

## Usage Examples

### Example 1: Offline Demo (No API Key)

```bash
set MOCK_EMBED=1 & set MOCK_LLM=1 & python rag_demo/rag_query.py "How do I contact support?"
```

### Example 2: With Real OpenAI API

```bash
# First, set your API key
set OPENAI_API_KEY=sk-...

# Then run
python rag_demo/build_index.py
python rag_demo/rag_query.py "How do I contact support?"
```

### Example 3: Agent with Mock LLM

```bash
set MOCK_EMBED=1 & set MOCK_LLM=1 & python agentic_rag/run_agent.py "Calculate 2 + 2"
```

---

## License

MIT — free to use and modify.

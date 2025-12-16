# Semantic Code Search Tool

A powerful semantic code search tool that uses **AutoGen 0.7+ agents**, **PostgreSQL with pgvector**, and **Anthropic Claude** for intelligent code analysis and natural language querying.

## Features

- **Semantic Search**: Find code by meaning, not just keywords
- **AI-Powered Analysis**: Uses Anthropic Claude to understand and explain code
- **Multi-Language Support**: Indexes Python, JavaScript, TypeScript, Go, Rust, Java, C/C++, and more
- **Efficient Vector Storage**: Uses PostgreSQL with pgvector and HNSW indexes for fast approximate nearest neighbor search
- **Incremental Updates**: Only re-indexes files that have changed (using content hashing)
- **Context-Aware Chunking**: Splits code into overlapping chunks for better semantic understanding

## Prerequisites

1. **PostgreSQL** with pgvector extension
   - PostgreSQL 14+ recommended
   - pgvector 0.5.0+ for HNSW index support

2. **Python 3.10+**

3. **Anthropic API Key** (for querying)

## Installation

### 1. Install pgvector in PostgreSQL

```bash
# Ubuntu/Debian
sudo apt install postgresql-16-pgvector

# Or compile from source
git clone https://github.com/pgvector/pgvector.git
cd pgvector
make
sudo make install
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install autogen-agentchat autogen-ext[anthropic] autogen-core psycopg[binary] sentence-transformers torch
```

## Usage

### Import Code from a Directory

Index all source code files from a directory:

```bash
python semantic_code_search.py --import-from-dir ./my_project \
    --postgresql-host localhost \
    --postgresql-user postgres \
    --postgresql-password your_password \
    --anthropic-api-key sk-ant-xxxxx
```

### Query the Codebase

Ask natural language questions about your code:

```bash
python semantic_code_search.py --prompt "How does the authentication system work?" \
    --postgresql-host localhost \
    --postgresql-user postgres \
    --postgresql-password your_password \
    --anthropic-api-key sk-ant-xxxxx
```

### View Statistics

Get an overview of the indexed codebase:

```bash
python semantic_code_search.py --stats \
    --postgresql-host localhost \
    --postgresql-user postgres \
    --postgresql-password your_password
```

### Combined Operations

Import and query in one command:

```bash
python semantic_code_search.py \
    --import-from-dir ./my_project \
    --prompt "What design patterns are used in this codebase?" \
    --postgresql-host localhost \
    --postgresql-user postgres \
    --postgresql-password your_password \
    --anthropic-api-key sk-ant-xxxxx
```

## Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--postgresql-host` | PostgreSQL server host | `localhost` |
| `--postgresql-port` | PostgreSQL server port | `5432` |
| `--postgresql-user` | PostgreSQL username | `postgres` |
| `--postgresql-password` | PostgreSQL password | (required) |
| `--postgresql-database` | Database name | `code_search` |
| `--anthropic-api-key` | Anthropic API key | `$ANTHROPIC_API_KEY` |
| `--model` | Anthropic model to use | `claude-sonnet-4-20250514` |
| `--import-from-dir` | Directory to import code from | - |
| `--prompt` | Natural language query | - |
| `--stats` | Show codebase statistics | - |

## Environment Variables

You can also set the Anthropic API key via environment variable:

```bash
export ANTHROPIC_API_KEY=sk-ant-xxxxx
```

## How It Works

### 1. Code Indexing

1. Recursively scans the specified directory for source files
2. Splits each file into overlapping chunks (default: 1000 chars with 200 char overlap)
3. Generates embeddings using the `all-MiniLM-L6-v2` model (384 dimensions)
4. Stores chunks and embeddings in PostgreSQL with pgvector

### 2. Vector Search

- Uses **HNSW (Hierarchical Navigable Small World)** index for fast approximate nearest neighbor search
- Configured with `m=16` and `ef_construction=64` for good accuracy/speed tradeoff
- Uses **cosine similarity** (`vector_cosine_ops`) which works best for text embeddings

### 3. AI Agent

- Uses **AutoGen 0.7+ AssistantAgent** with function calling
- Model: Anthropic Claude (configurable)
- Tools available to the agent:
  - `search_codebase`: Semantic search over indexed code
  - `get_codebase_stats`: Get statistics about the indexed codebase

## Database Schema

```sql
CREATE TABLE code_chunks (
    id SERIAL PRIMARY KEY,
    file_path TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    language TEXT,
    embedding vector(384) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(file_path, chunk_index)
);

-- HNSW index for fast similarity search
CREATE INDEX code_chunks_embedding_hnsw_idx 
ON code_chunks 
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

## Supported File Types

The tool indexes files with the following extensions:

- **Python**: `.py`
- **JavaScript/TypeScript**: `.js`, `.ts`, `.jsx`, `.tsx`
- **Systems**: `.c`, `.cpp`, `.h`, `.hpp`, `.rs`, `.go`
- **JVM**: `.java`, `.kt`, `.scala`
- **Web**: `.html`, `.css`, `.scss`, `.sass`, `.less`
- **Config**: `.json`, `.yaml`, `.yml`, `.xml`, `.toml`, `.ini`
- **Shell**: `.sh`, `.bash`, `.zsh`
- **Docs**: `.md`, `.rst`, `.txt`
- **Other**: `.rb`, `.php`, `.swift`, `.cs`, `.sql`

## Example Queries

```bash
# Understanding architecture
--prompt "Explain the overall architecture of this application"

# Finding specific functionality
--prompt "Where is user authentication implemented?"

# Understanding patterns
--prompt "What design patterns are used in this codebase?"

# Finding dependencies
--prompt "What external APIs does this project call?"

# Code review
--prompt "Are there any potential security issues in the authentication code?"

# Learning
--prompt "How does the database connection pooling work?"
```

## Troubleshooting

### pgvector extension not found

Make sure pgvector is installed in your PostgreSQL:

```sql
CREATE EXTENSION vector;
```

### Connection refused

Check that PostgreSQL is running and accepting connections:

```bash
pg_isready -h localhost -p 5432
```

### Out of memory during embedding

The embedding model requires some memory. If you run out of memory, try processing smaller directories or increasing available RAM.

## License

MIT License

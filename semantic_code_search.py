#!/usr/bin/env python3
"""
Semantic Code Search Tool
=========================
A semantic code search tool using AutoGen 0.7+ agents, PostgreSQL with pgvector,
and Anthropic Claude for intelligent code analysis and querying.

Requirements:
    pip install autogen-agentchat autogen-ext[anthropic] psycopg[binary] sentence-transformers

Usage:
    # Import code from a directory
    python semantic_code_search.py --import-from-dir ./my_project \
        --postgresql-host localhost --postgresql-user postgres \
        --postgresql-password secret --anthropic-api-key sk-ant-xxx

    # Query the codebase
    python semantic_code_search.py --prompt "How does the authentication system work?" \
        --postgresql-host localhost --postgresql-user postgres \
        --postgresql-password secret --anthropic-api-key sk-ant-xxx
"""

import argparse
import asyncio
import hashlib
import os
import sys
from pathlib import Path
from typing import Optional

import psycopg
from psycopg import sql
from psycopg.rows import dict_row
from sentence_transformers import SentenceTransformer

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from autogen_core.tools import FunctionTool
from autogen_ext.models.anthropic import AnthropicChatCompletionClient


# Supported source code file extensions
SOURCE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".scala", ".sh",
    ".bash", ".zsh", ".sql", ".html", ".css", ".scss", ".sass", ".less",
    ".json", ".yaml", ".yml", ".xml", ".toml", ".ini", ".cfg", ".conf",
    ".md", ".rst", ".txt", ".dockerfile", ".makefile", ".cmake",
}

# Embedding model - using a lightweight model that produces 384-dimensional embeddings
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


class PostgresVectorStore:
    """PostgreSQL vector store with pgvector for semantic code search."""
    
    def __init__(
        self,
        host: str,
        port: int,
        user: str,
        password: str,
        database: str = "code_search"
    ):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.conn: Optional[psycopg.Connection] = None
        self.embedding_model: Optional[SentenceTransformer] = None
    
    def _get_connection_string(self, database: Optional[str] = None) -> str:
        """Build PostgreSQL connection string."""
        db = database or self.database
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{db}"
    
    def _load_embedding_model(self) -> SentenceTransformer:
        """Load the embedding model lazily."""
        if self.embedding_model is None:
            print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}...")
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self.embedding_model
    
    def connect(self) -> None:
        """Connect to PostgreSQL database."""
        self.conn = psycopg.connect(
            self._get_connection_string(),
            row_factory=dict_row
        )
    
    def close(self) -> None:
        """Close the database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None
    
    def create_database_if_not_exists(self) -> None:
        """Create the database if it doesn't exist."""
        # Connect to default 'postgres' database to create our database
        conn = psycopg.connect(
            self._get_connection_string("postgres"),
            autocommit=True
        )
        try:
            with conn.cursor() as cur:
                # Check if database exists
                cur.execute(
                    "SELECT 1 FROM pg_database WHERE datname = %s",
                    (self.database,)
                )
                if not cur.fetchone():
                    print(f"Creating database: {self.database}")
                    # Use SQL composition for safe identifier quoting
                    cur.execute(
                        sql.SQL("CREATE DATABASE {}").format(
                            sql.Identifier(self.database)
                        )
                    )
                else:
                    print(f"Database '{self.database}' already exists")
        finally:
            conn.close()
    
    def create_schema(self) -> None:
        """Create the pgvector extension and code_chunks table with HNSW index."""
        if not self.conn:
            raise RuntimeError("Not connected to database")
        
        with self.conn.cursor() as cur:
            # Create pgvector extension
            print("Creating pgvector extension...")
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            
            # Create the code_chunks table
            print("Creating code_chunks table...")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS code_chunks (
                    id SERIAL PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    language TEXT,
                    embedding vector({EMBEDDING_DIMENSION}) NOT NULL,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(file_path, chunk_index)
                )
            """)
            
            # Create HNSW index for approximate nearest neighbor search
            # Using cosine similarity (vector_cosine_ops) which is best for text embeddings
            print("Creating HNSW index for vector similarity search...")
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS code_chunks_embedding_hnsw_idx 
                ON code_chunks 
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
            """)
            
            # Create additional indexes for filtering
            cur.execute("""
                CREATE INDEX IF NOT EXISTS code_chunks_file_path_idx 
                ON code_chunks (file_path)
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS code_chunks_language_idx 
                ON code_chunks (language)
            """)
            
            self.conn.commit()
            print("Schema created successfully")
    
    def get_file_hash(self, content: str) -> str:
        """Generate a hash for file content to detect changes."""
        return hashlib.sha256(content.encode()).hexdigest()
    
    def chunk_code(self, content: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
        """Split code into overlapping chunks for better context."""
        lines = content.split('\n')
        chunks = []
        current_chunk = []
        current_size = 0
        
        for line in lines:
            line_size = len(line) + 1  # +1 for newline
            
            if current_size + line_size > chunk_size and current_chunk:
                # Save current chunk
                chunks.append('\n'.join(current_chunk))
                
                # Keep overlap lines for context
                overlap_lines = []
                overlap_size = 0
                for prev_line in reversed(current_chunk):
                    if overlap_size + len(prev_line) + 1 <= overlap:
                        overlap_lines.insert(0, prev_line)
                        overlap_size += len(prev_line) + 1
                    else:
                        break
                
                current_chunk = overlap_lines
                current_size = overlap_size
            
            current_chunk.append(line)
            current_size += line_size
        
        # Add final chunk
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        return chunks
    
    def detect_language(self, file_path: str) -> str:
        """Detect programming language from file extension."""
        ext = Path(file_path).suffix.lower()
        language_map = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".jsx": "javascript",
            ".tsx": "typescript",
            ".java": "java",
            ".c": "c",
            ".cpp": "cpp",
            ".h": "c",
            ".hpp": "cpp",
            ".cs": "csharp",
            ".go": "go",
            ".rs": "rust",
            ".rb": "ruby",
            ".php": "php",
            ".swift": "swift",
            ".kt": "kotlin",
            ".scala": "scala",
            ".sh": "bash",
            ".bash": "bash",
            ".zsh": "zsh",
            ".sql": "sql",
            ".html": "html",
            ".css": "css",
            ".scss": "scss",
            ".sass": "sass",
            ".less": "less",
            ".json": "json",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".xml": "xml",
            ".toml": "toml",
            ".md": "markdown",
            ".rst": "restructuredtext",
        }
        return language_map.get(ext, "unknown")
    
    def embed_text(self, text: str) -> list[float]:
        """Generate embedding vector for text."""
        model = self._load_embedding_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def import_file(self, file_path: str) -> int:
        """Import a single file into the vector store. Returns number of chunks added."""
        if not self.conn:
            raise RuntimeError("Not connected to database")
        
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception as e:
            print(f"  Warning: Could not read {file_path}: {e}")
            return 0
        
        if not content.strip():
            return 0
        
        file_hash = self.get_file_hash(content)
        language = self.detect_language(file_path)
        
        with self.conn.cursor() as cur:
            # Check if file already exists with same hash
            cur.execute(
                "SELECT file_hash FROM code_chunks WHERE file_path = %s LIMIT 1",
                (file_path,)
            )
            existing = cur.fetchone()
            
            if existing and existing['file_hash'] == file_hash:
                return 0  # File unchanged
            
            # Delete old chunks if file changed
            if existing:
                cur.execute("DELETE FROM code_chunks WHERE file_path = %s", (file_path,))
            
            # Chunk the content and insert
            chunks = self.chunk_code(content)
            for i, chunk in enumerate(chunks):
                # Create context-aware text for embedding
                embed_text = f"File: {file_path}\nLanguage: {language}\n\n{chunk}"
                embedding = self.embed_text(embed_text)
                
                cur.execute(
                    """
                    INSERT INTO code_chunks (file_path, file_hash, chunk_index, content, language, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (file_path, chunk_index) DO UPDATE SET
                        file_hash = EXCLUDED.file_hash,
                        content = EXCLUDED.content,
                        language = EXCLUDED.language,
                        embedding = EXCLUDED.embedding
                    """,
                    (file_path, file_hash, i, chunk, language, embedding)
                )
            
            self.conn.commit()
            return len(chunks)
    
    def import_directory(self, directory: str) -> dict:
        """Import all source files from a directory recursively."""
        stats = {"files_processed": 0, "chunks_added": 0, "files_skipped": 0}
        directory_path = Path(directory).resolve()
        
        print(f"Scanning directory: {directory_path}")
        
        for file_path in directory_path.rglob("*"):
            # Skip hidden files and directories
            if any(part.startswith('.') for part in file_path.parts):
                continue
            
            # Skip common non-source directories
            skip_dirs = {'node_modules', '__pycache__', 'venv', 'env', '.git', 'dist', 'build'}
            if any(d in file_path.parts for d in skip_dirs):
                continue
            
            if not file_path.is_file():
                continue
            
            if file_path.suffix.lower() not in SOURCE_EXTENSIONS:
                stats["files_skipped"] += 1
                continue
            
            rel_path = str(file_path.relative_to(directory_path))
            print(f"  Processing: {rel_path}")
            
            chunks_added = self.import_file(str(file_path))
            stats["files_processed"] += 1
            stats["chunks_added"] += chunks_added
        
        return stats
    
    def search_similar(
        self,
        query: str,
        limit: int = 10,
        language_filter: Optional[str] = None
    ) -> list[dict]:
        """Search for code chunks similar to the query using cosine distance."""
        if not self.conn:
            raise RuntimeError("Not connected to database")
        
        query_embedding = self.embed_text(query)
        
        with self.conn.cursor() as cur:
            # Use the <=> operator for cosine distance (lower is more similar)
            # Results are ordered by similarity (ascending distance)
            if language_filter:
                cur.execute(
                    """
                    SELECT 
                        id,
                        file_path,
                        chunk_index,
                        content,
                        language,
                        embedding <=> %s::vector AS distance
                    FROM code_chunks
                    WHERE language = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, language_filter, query_embedding, limit)
                )
            else:
                cur.execute(
                    """
                    SELECT 
                        id,
                        file_path,
                        chunk_index,
                        content,
                        language,
                        embedding <=> %s::vector AS distance
                    FROM code_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, query_embedding, limit)
                )
            
            results = cur.fetchall()
            return [dict(r) for r in results]
    
    def get_stats(self) -> dict:
        """Get statistics about the vector store."""
        if not self.conn:
            raise RuntimeError("Not connected to database")
        
        with self.conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) as total_chunks FROM code_chunks")
            total_chunks = cur.fetchone()['total_chunks']
            
            cur.execute("SELECT COUNT(DISTINCT file_path) as total_files FROM code_chunks")
            total_files = cur.fetchone()['total_files']
            
            cur.execute("""
                SELECT language, COUNT(*) as count 
                FROM code_chunks 
                GROUP BY language 
                ORDER BY count DESC
            """)
            languages = cur.fetchall()
            
            return {
                "total_chunks": total_chunks,
                "total_files": total_files,
                "languages": {r['language']: r['count'] for r in languages}
            }


class SemanticCodeSearchAgent:
    """AutoGen-based agent for semantic code search using Anthropic Claude."""
    
    def __init__(
        self,
        vector_store: PostgresVectorStore,
        anthropic_api_key: str,
        model: str = "claude-sonnet-4-20250514"
    ):
        self.vector_store = vector_store
        self.anthropic_api_key = anthropic_api_key
        self.model = model
        self.model_client: Optional[AnthropicChatCompletionClient] = None
        self.agent: Optional[AssistantAgent] = None
    
    def _create_search_tool(self) -> FunctionTool:
        """Create a search tool for the agent."""
        async def search_codebase(
            query: str,
            limit: int = 5,
            language: Optional[str] = None
        ) -> str:
            """
            Search the codebase for code related to the query.
            
            Args:
                query: Natural language description of what you're looking for
                limit: Maximum number of results to return (default: 5)
                language: Optional filter by programming language (e.g., 'python', 'javascript')
            
            Returns:
                Relevant code snippets with file paths and similarity scores
            """
            results = self.vector_store.search_similar(query, limit=limit, language_filter=language)
            
            if not results:
                return "No relevant code found for the given query."
            
            output_parts = [f"Found {len(results)} relevant code snippets:\n"]
            
            for i, result in enumerate(results, 1):
                similarity = 1 - result['distance']  # Convert distance to similarity
                output_parts.append(f"\n--- Result {i} ---")
                output_parts.append(f"File: {result['file_path']}")
                output_parts.append(f"Language: {result['language']}")
                output_parts.append(f"Similarity: {similarity:.2%}")
                output_parts.append(f"Content:\n```{result['language']}\n{result['content']}\n```")
            
            return "\n".join(output_parts)
        
        return FunctionTool(
            func=search_codebase,
            description="Search the codebase for code related to a natural language query"
        )
    
    def _create_stats_tool(self) -> FunctionTool:
        """Create a stats tool for the agent."""
        async def get_codebase_stats() -> str:
            """
            Get statistics about the indexed codebase.
            
            Returns:
                Statistics including total files, chunks, and language breakdown
            """
            stats = self.vector_store.get_stats()
            
            output_parts = [
                "Codebase Statistics:",
                f"  Total files indexed: {stats['total_files']}",
                f"  Total code chunks: {stats['total_chunks']}",
                "\nLanguage breakdown:"
            ]
            
            for lang, count in stats['languages'].items():
                output_parts.append(f"  {lang}: {count} chunks")
            
            return "\n".join(output_parts)
        
        return FunctionTool(
            func=get_codebase_stats,
            description="Get statistics about the indexed codebase"
        )
    
    async def initialize(self) -> None:
        """Initialize the AutoGen agent with tools."""
        print(f"Initializing Anthropic model client with model: {self.model}")
        
        self.model_client = AnthropicChatCompletionClient(
            model=self.model,
            api_key=self.anthropic_api_key,
            max_tokens=4096,
            temperature=0.7
        )
        
        # Create tools
        search_tool = self._create_search_tool()
        stats_tool = self._create_stats_tool()
        
        # Create the assistant agent with tools
        self.agent = AssistantAgent(
            name="code_analyst",
            model_client=self.model_client,
            tools=[search_tool, stats_tool],
            system_message="""You are an expert code analyst assistant. Your role is to help users 
understand codebases by searching for and explaining code.

When a user asks about code or the codebase:
1. Use the search_codebase tool to find relevant code snippets
2. Analyze the results and provide clear explanations
3. If needed, perform multiple searches with different queries to get comprehensive results
4. Explain code patterns, architecture decisions, and how different parts work together

When explaining code:
- Be thorough but concise
- Highlight important patterns and practices
- Point out potential issues or improvements if relevant
- Reference specific file paths and line ranges when discussing code

You can also use get_codebase_stats to provide an overview of the indexed codebase.""",
            description="An AI assistant that helps analyze and understand codebases using semantic search",
            reflect_on_tool_use=True,
            max_tool_iterations=5
        )
        
        print("Agent initialized successfully")
    
    async def query(self, prompt: str) -> str:
        """Query the agent with a prompt about the codebase."""
        if not self.agent:
            raise RuntimeError("Agent not initialized. Call initialize() first.")
        
        print(f"\nProcessing query: {prompt}\n")
        print("-" * 60)
        
        result = await self.agent.run(task=prompt)
        
        # Extract the final response from the agent
        final_response = ""
        for message in reversed(result.messages):
            if hasattr(message, 'content') and isinstance(message.content, str):
                final_response = message.content
                break
        
        return final_response
    
    async def close(self) -> None:
        """Clean up resources."""
        if self.model_client:
            await self.model_client.close()


async def main():
    """Main entry point for the semantic code search tool."""
    parser = argparse.ArgumentParser(
        description="Semantic Code Search Tool - Search and analyze code using AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Import code from a directory
  python semantic_code_search.py --import-from-dir ./my_project \\
      --postgresql-host localhost --postgresql-user postgres \\
      --postgresql-password secret --anthropic-api-key sk-ant-xxx

  # Query the codebase
  python semantic_code_search.py --prompt "How does authentication work?" \\
      --postgresql-host localhost --postgresql-user postgres \\
      --postgresql-password secret --anthropic-api-key sk-ant-xxx
        """
    )
    
    # PostgreSQL connection arguments
    parser.add_argument(
        "--postgresql-host",
        default="localhost",
        help="PostgreSQL host (default: localhost)"
    )
    parser.add_argument(
        "--postgresql-port",
        type=int,
        default=5432,
        help="PostgreSQL port (default: 5432)"
    )
    parser.add_argument(
        "--postgresql-user",
        default="postgres",
        help="PostgreSQL user (default: postgres)"
    )
    parser.add_argument(
        "--postgresql-password",
        required=True,
        help="PostgreSQL password"
    )
    parser.add_argument(
        "--postgresql-database",
        default="code_search",
        help="PostgreSQL database name (default: code_search)"
    )
    
    # Anthropic API key
    parser.add_argument(
        "--anthropic-api-key",
        default=os.environ.get("ANTHROPIC_API_KEY"),
        help="Anthropic API key (can also be set via ANTHROPIC_API_KEY env var)"
    )
    
    # Action arguments
    parser.add_argument(
        "--import-from-dir",
        metavar="DIR",
        help="Import source code files from the specified directory"
    )
    parser.add_argument(
        "--prompt",
        metavar="PROMPT",
        help="Query the codebase with the specified prompt"
    )
    
    # Optional arguments
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-20250514",
        help="Anthropic model to use (default: claude-sonnet-4-20250514)"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show codebase statistics"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.import_from_dir and not args.prompt and not args.stats:
        parser.error("At least one of --import-from-dir, --prompt, or --stats is required")
    
    if args.prompt and not args.anthropic_api_key:
        parser.error("--anthropic-api-key is required when using --prompt")
    
    # Initialize vector store
    vector_store = PostgresVectorStore(
        host=args.postgresql_host,
        port=args.postgresql_port,
        user=args.postgresql_user,
        password=args.postgresql_password,
        database=args.postgresql_database
    )
    
    try:
        # Create database if needed
        vector_store.create_database_if_not_exists()
        
        # Connect to the database
        vector_store.connect()
        
        # Create schema (tables and indexes)
        vector_store.create_schema()
        
        # Handle import
        if args.import_from_dir:
            if not os.path.isdir(args.import_from_dir):
                print(f"Error: Directory not found: {args.import_from_dir}", file=sys.stderr)
                sys.exit(1)
            
            print(f"\nImporting code from: {args.import_from_dir}")
            stats = vector_store.import_directory(args.import_from_dir)
            print(f"\nImport complete:")
            print(f"  Files processed: {stats['files_processed']}")
            print(f"  Chunks added: {stats['chunks_added']}")
            print(f"  Files skipped: {stats['files_skipped']}")
        
        # Handle stats
        if args.stats:
            stats = vector_store.get_stats()
            print("\nCodebase Statistics:")
            print(f"  Total files indexed: {stats['total_files']}")
            print(f"  Total code chunks: {stats['total_chunks']}")
            print("\nLanguage breakdown:")
            for lang, count in stats['languages'].items():
                print(f"  {lang}: {count} chunks")
        
        # Handle prompt
        if args.prompt:
            agent = SemanticCodeSearchAgent(
                vector_store=vector_store,
                anthropic_api_key=args.anthropic_api_key,
                model=args.model
            )
            
            try:
                await agent.initialize()
                response = await agent.query(args.prompt)
                print("\n" + "=" * 60)
                print("RESPONSE:")
                print("=" * 60)
                print(response)
            finally:
                await agent.close()
    
    finally:
        vector_store.close()


if __name__ == "__main__":
    asyncio.run(main())

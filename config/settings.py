from pydantic_settings import BaseSettings
from typing import List, Optional


class Settings(BaseSettings):
    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: Optional[str] = None
    qdrant_collection: str = "second_brain"

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: Optional[str] = None

    # ── Claude / AI ───────────────────────────────────────────────────────────
    anthropic_api_key: Optional[str] = None
    claude_model: str = "claude-sonnet-4-6"

    # ── Auth / PostgreSQL ─────────────────────────────────────────────────────
    database_url: str = "postgresql://sbuser:sbpassword123@localhost:5432/second_brain"
    jwt_secret: str = "second-brain-super-secret-key-change-in-production"
    jwt_expire_minutes: int = 1440  # 24h

    # ── Connector toggles ─────────────────────────────────────────────────────
    enable_google_sheets: bool = True
    enable_gmail: bool = True
    enable_filesystem: bool = True
    enable_discord: bool = True

    # ── Google (Sheets + Gmail) ───────────────────────────────────────────────
    google_credentials_file: str = "credentials.json"
    google_token_file: str = "token.json"
    sheets_ids: str = ""
    gmail_days_back: int = 90
    gmail_label_filter: str = "INBOX"
    gmail_filter_to: Optional[str] = None
    gmail_filter_from: Optional[str] = None
    gmail_filter_subject: Optional[str] = None

    # ── Discord ───────────────────────────────────────────────────────────────
    discord_bot_token: Optional[str] = None
    discord_guild_ids: str = ""
    discord_channel_ids: str = ""
    discord_days_back: int = 180
    discord_allowed_user_id: Optional[str] = None

    # ── Source priority boosts (additive score boost at query re-ranking) ────────
    source_priority_sheets:     float = 0.3   # google_sheets — authoritative
    source_priority_gmail:      float = 0.2   # gmail — communication context
    source_priority_filesystem: float = 0.1   # filesystem — supporting docs
    source_priority_discord:    float = 0.0   # discord — lowest

    # ── LLM / Embedding provider ──────────────────────────────────────────────
    llm_provider: str = "anthropic"        # "anthropic" | "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_llm_model: str = "llama3.1:8b"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_top_k: int = 6

    # ── File System ───────────────────────────────────────────────────────────
    fs_watch_dirs: str = "./docs"
    fs_extensions: str = "pdf,docx,txt,md,xlsx,csv"
    fs_relevance_filter: bool = True
    fs_filter_invoices: bool = True
    fs_filter_dry_run: bool = False

    # ── Scheduling ────────────────────────────────────────────────────────────
    schedule_sheets: str = "*/15 * * * *"
    schedule_gmail: str = "0 */1 * * *"
    schedule_discord: str = "0 */6 * * *"
    schedule_filesystem: str = "0 2 * * *"

    # ── Server ────────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Startup ───────────────────────────────────────────────────────────────
    ingest_on_startup: bool = False

    # ── Derived properties ────────────────────────────────────────────────────
    @property
    def sheets_id_list(self) -> List[str]:
        return [s.strip() for s in self.sheets_ids.split(",") if s.strip()]

    @property
    def discord_guild_id_list(self) -> List[int]:
        return [int(s.strip()) for s in self.discord_guild_ids.split(",") if s.strip()]

    @property
    def discord_channel_id_list(self) -> List[int]:
        return [int(s.strip()) for s in self.discord_channel_ids.split(",") if s.strip()]

    @property
    def fs_watch_dir_list(self) -> List[str]:
        return [s.strip() for s in self.fs_watch_dirs.split(",") if s.strip()]

    @property
    def fs_extension_list(self) -> List[str]:
        return [s.strip().lower() for s in self.fs_extensions.split(",") if s.strip()]

    @property
    def enabled_sources(self) -> List[str]:
        sources = []
        if self.enable_google_sheets: sources.append("google_sheets")
        if self.enable_gmail:         sources.append("gmail")
        if self.enable_filesystem:    sources.append("filesystem")
        if self.enable_discord:       sources.append("discord")
        return sources

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()

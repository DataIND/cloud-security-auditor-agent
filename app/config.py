"""Application settings, loaded from the environment and validated at startup."""

from functools import lru_cache
from typing import Annotated, Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

LLMProviderName = Literal["ollama", "openai", "openai_compatible", "anthropic", "none"]
CommaList = Annotated[list[str], NoDecode]

DEV_JWT_SECRET = "dev-only-secret-change-me-0123456789abcdef"  # noqa: S105


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = True

    # --- Storage and queue ---
    database_url: str = "postgresql+psycopg://auditor:auditor@localhost:5432/auditor"
    redis_url: str = "redis://localhost:6379/0"

    # --- Authentication ---
    auth_mode: Literal["hs256", "jwks"] = "hs256"
    jwt_secret: SecretStr = SecretStr(DEV_JWT_SECRET)
    jwt_issuer: str = "cloud-security-auditor"
    jwt_audience: str = "cloud-security-auditor-api"
    jwks_url: str | None = None
    require_four_eyes: bool = True
    """When true, the person who started an audit cannot approve its fixes."""

    # --- AWS ---
    allowed_account_ids: CommaList = []
    """Accounts this deployment may touch. Empty means none."""
    audit_role_arn_template: str = "arn:aws:iam::{account_id}:role/CloudAuditorReadOnly"
    fix_role_arn_template: str = "arn:aws:iam::{account_id}:role/CloudAuditorRemediation"
    aws_external_id: SecretStr | None = None
    aws_endpoint_url: str | None = None
    """Only for the demo stack and tests, where it points at a mock AWS server."""
    default_regions: CommaList = ["us-east-1"]
    admin_ports: CommaList = ["22", "3389"]
    access_key_max_age_days: int = Field(default=90, ge=1)

    # --- LLM ---
    llm_provider: LLMProviderName = "ollama"
    llm_model: str = "qwen3:4b"
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_timeout_seconds: float = Field(default=180, gt=0)
    llm_max_output_tokens: int = Field(default=1024, ge=128)
    llm_context_tokens: int = Field(default=8192, ge=2048)
    """Context window requested from Ollama, whose own default silently truncates prompts."""
    llm_effort: Literal["none", "low", "medium", "high"] = "low"
    """Reasoning effort, used by Claude only. Use "none" for models without this option."""
    llm_concurrency: int = Field(default=1, ge=1, le=32)
    llm_max_explained_findings: int = Field(default=20, ge=0)
    llm_max_tool_calls: int = Field(default=4, ge=0, le=20)
    llm_critic_enabled: bool = True
    llm_input_price_per_mtok: float = Field(default=0, ge=0)
    llm_output_price_per_mtok: float = Field(default=0, ge=0)

    # --- Per-audit limits ---
    audit_max_tokens: int = Field(default=200_000, ge=0)
    audit_max_cost_usd: float = Field(default=1.0, ge=0)
    chat_max_tokens_per_request: int = Field(default=20_000, ge=1000)
    """For one question, without the tokens a model may use for reasoning."""
    chat_requests_per_minute: int = Field(default=10, ge=1)
    audits_per_hour: int = Field(default=20, ge=1)
    max_revisions: int = Field(default=2, ge=0, le=5)
    approval_ttl_hours: int = Field(default=72, ge=1)

    # --- Retrieval ---
    qdrant_url: str | None = "http://localhost:6333"
    """Set to "none" to search with BM25 only."""
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "guidance"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str | None = "BAAI/bge-reranker-base"
    """Set to "none" to skip reranking."""
    model_cache_dir: str = ".model-cache"
    rag_corpus_dir: str = "app/rag/corpus"
    rag_top_k: int = Field(default=4, ge=1, le=20)
    rag_llm_grading: bool = True

    # --- Worker recovery ---
    worker_lease_seconds: int = Field(default=120, ge=30)
    queue_grace_seconds: int = Field(default=900, ge=10)
    """A waiting audit gets a new job after this time, in case its first one was lost."""
    max_attempts: int = Field(default=5, ge=1)

    # --- Tracing (optional) ---
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None

    @field_validator("allowed_account_ids", "default_regions", "admin_ports", mode="before")
    @classmethod
    def _split_commas(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("reranker_model", "qdrant_url", mode="before")
    @classmethod
    def _none_disables(cls, value: object) -> object:
        return None if isinstance(value, str) and value.lower() in {"", "none"} else value

    @model_validator(mode="after")
    def _check(self) -> Self:
        for account_id in self.allowed_account_ids:
            if not (account_id.isdigit() and len(account_id) == 12):
                raise ValueError(f"ALLOWED_ACCOUNT_IDS: {account_id!r} is not a 12-digit account ID")
        if self.auth_mode == "jwks" and not self.jwks_url:
            raise ValueError("AUTH_MODE=jwks needs JWKS_URL")
        if self.llm_provider in {"openai", "anthropic"} and not self.llm_api_key:
            raise ValueError(f"LLM_PROVIDER={self.llm_provider} needs LLM_API_KEY")
        if self.llm_provider == "openai_compatible" and not self.llm_base_url:
            raise ValueError("LLM_PROVIDER=openai_compatible needs LLM_BASE_URL")
        if self.environment == "production":
            self._check_production()
        return self

    def _check_production(self) -> None:
        if self.auth_mode == "hs256":
            secret = self.jwt_secret.get_secret_value()
            if secret == DEV_JWT_SECRET or len(secret) < 32:
                raise ValueError("Production needs its own JWT_SECRET of at least 32 characters")
        if self.aws_endpoint_url:
            raise ValueError("AWS_ENDPOINT_URL must not be set in production")
        hosted = self.llm_provider in {"openai", "anthropic"}
        if hosted and not (self.llm_input_price_per_mtok and self.llm_output_price_per_mtok):
            raise ValueError("Cost limits need LLM_INPUT_PRICE_PER_MTOK and LLM_OUTPUT_PRICE_PER_MTOK")


@lru_cache
def get_settings() -> Settings:
    return Settings()

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_ROOT = Path(__file__).parents[2] / ".env"

class ChConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_ROOT, env_prefix="CLICKHOUSE_")

    host: str
    port: int
    user: str
    password: str
    db: str = "default"

@lru_cache
def ch_config():
    return ChConfig()

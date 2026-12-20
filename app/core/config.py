from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PLANT_")

    weights_dir: Path = Path(__file__).resolve().parents[2] / "weights"
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_pixels: int = Field(default=25_000_000, gt=0)
    cpu_threads: int = Field(default=2, ge=1)
    max_concurrent: int = Field(default=2, ge=1)
    db_config: Path | None = None

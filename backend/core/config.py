from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DATABASE_URL: str

    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    CRON_SECRET: Optional[str] = None
    MLOPS_ADMIN_EMAILS: str = ""
    LOCAL_AUTO_SYNC_SECONDS: int = 0

    @property
    def mlops_admin_emails_set(self) -> set[str]:
        return {
            email.strip().lower()
            for email in self.MLOPS_ADMIN_EMAILS.split(",")
            if email.strip()
        }

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

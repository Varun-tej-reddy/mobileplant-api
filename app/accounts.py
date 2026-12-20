"""Account input validation and the public session contract."""

import re
from datetime import datetime

from pydantic import BaseModel, Field, SecretStr, field_validator


class Registration(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_]{3,32}$")
    gmail: str = Field(max_length=254)
    full_name: str = Field(min_length=1, max_length=100)
    phone: str
    password: SecretStr = Field(min_length=8, max_length=128)

    @field_validator("username", "gmail", "full_name", "phone", mode="before")
    @classmethod
    def strip_spaces(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("gmail")
    @classmethod
    def validate_gmail(cls, value: str) -> str:
        value = value.lower()
        if not re.fullmatch(r"[a-z0-9]+(?:\.[a-z0-9]+)*(?:\+[a-z0-9._-]+)?@gmail\.com", value):
            raise ValueError("Enter a valid Gmail address.")
        return value

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value: str) -> str:
        value = re.sub(r"[()\s-]", "", value)
        if not re.fullmatch(r"\+?[0-9]{7,15}", value):
            raise ValueError("Enter a phone number with 7 to 15 digits.")
        return value


class Login(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)
    password: SecretStr = Field(min_length=1, max_length=128)


class Profile(BaseModel):
    id: int
    username: str
    gmail: str
    full_name: str
    phone: str


class Session(BaseModel):
    access_token: str
    user: Profile
    expires_at: datetime

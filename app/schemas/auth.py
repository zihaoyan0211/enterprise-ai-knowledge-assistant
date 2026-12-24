import uuid
from datetime import datetime

from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    ConfigDict,
    SecretStr,
)


class UserRegister(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    email: EmailStr

    password: SecretStr = Field(
        min_length=12,
        max_length=128,
    )


class UserResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True,
    )

    id: uuid.UUID

    email: EmailStr

    role: str

    created_at: datetime


class TokenResponse(BaseModel):

    access_token: str

    token_type: str = "bearer"

    expires_in: int

    
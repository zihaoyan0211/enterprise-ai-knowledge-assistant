import uuid

from datetime import datetime, timedelta, timezone

import jwt

from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash

from app.core.config import get_settings


password_hasher = PasswordHash.recommended()

#
DUMMY_HASH = password_hasher.hash(
    "dummy-password-not-used-for-login"
)


class InvalidAccessToken(Exception):
    pass


def hash_password(password: str) -> str:

    return password_hasher.hash(password)


def verify_password(
        plain_password: str,
        hashed_password: str,
) -> bool:

    return password_hasher.verify(
        plain_password,
        hashed_password,
    )


def validate_jwt_config() -> None:

    settings = get_settings()

    if len(settings.jwt_secret.encode("utf-8")) < 32:

        raise RuntimeError(
            "JWT_SECRET must contain at least 32 bytes"
        )

    if settings.jwt_algorithm != "HS256":

        raise RuntimeError(
            "Unsupported JWT algorithm"
        )

    if settings.jwt_access_token_expire_minutes <= 0:

        raise RuntimeError(
            "JWT expiration must be positive"
        )


def create_access_token(
        user_id: uuid.UUID,
        expires_delta: timedelta | None = None,
) -> str:

    settings = get_settings()

    validate_jwt_config()

    now = datetime.now(timezone.utc)

    if expires_delta is None:

        expires_delta = timedelta(
            minutes=settings.jwt_access_token_expire_minutes
        )

    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + expires_delta,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "type": "access",
        "jti": str(uuid.uuid4()),
    }

    return jwt.encode(
        payload,
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(
        token: str,
) -> uuid.UUID:

    settings = get_settings()

    validate_jwt_config()

    try:

        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={
                "require": [
                    "sub",
                    "iat",
                    "exp",
                    "iss",
                    "aud",
                    "type",
                    "jti",
                ],
            },
        )

        if payload["type"] != "access":

            raise InvalidAccessToken(
                "Invalid token type"
            )

        return uuid.UUID(payload["sub"])

    except(
        InvalidTokenError,
        ValueError,
        TypeError,
    ) as exc:

        raise InvalidAccessToken(
            "Invalid or expired access token"
        ) from exc
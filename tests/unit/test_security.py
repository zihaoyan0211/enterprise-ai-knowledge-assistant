import uuid

from datetime import timedelta

import pytest

from app.core.security import (
    hash_password,
    verify_password,
    create_access_token,
    decode_access_token,
    InvalidAccessToken,
)


def test_password_is_hashed():

    password = "SecurePassword123!"

    hashed = hash_password(password)

    assert hashed != password

    assert hashed.startswith("$argon2id$")


def test_correct_password():

    password = "SecurePassword123!"

    hashed = hash_password(password)

    assert verify_password(
        password,
        hashed,
    )


def test_wrong_password():

    hashed = hash_password(
        "SecurePassword123!"
    )

    assert not verify_password(
        "WrongPassword",
        hashed,
    )


def test_passwords_use_random_salt():

    password = "SecurePassword123!"

    first = hash_password(password)

    second = hash_password(password)

    assert first != second


def test_jwt_round_trip():

    user_id = uuid.uuid4()

    token = create_access_token(user_id)

    decoded_user_id = decode_access_token(token)

    assert decoded_user_id == user_id


def test_expired_token():

    token = create_access_token(
        uuid.uuid4(),
        expires_delta=timedelta(seconds=-60),
    )

    with pytest.raises(InvalidAccessToken):

        decode_access_token(token)


def test_tampered_token():

    token = create_access_token(uuid.uuid4())

    header, payload, signature = token.split(".")

    replacement = (
        "A" if signature[0] != "A" else "B"
    )

    invalid_signature = (
        replacement + signature[1:]
    )

    invalid_token = (
        f"{header}.{payload}.{invalid_signature}"
    )

    with pytest.raises(InvalidAccessToken):

        decode_access_token(invalid_token)
import os
import asyncio

import pytest

from fastapi.testclient import TestClient

from sqlalchemy.engine import make_url

from sqlalchemy.ext.asyncio import (
    create_async_engine,
    async_sessionmaker,
)

from sqlalchemy.pool import NullPool

from app.main import create_app
from app.db.session import get_db


@pytest.fixture
def test_database_url():

    url = os.environ.get(
        "TEST_DATABASE_URL"
    )

    if not url:

        pytest.fail(
            "TEST_DATABASE_URL is not configured"
        )

    if make_url(url).database != "knowledge_test_db":

        pytest.fail(
            "Refusing to run against a non-test database"
        )

    return url


@pytest.fixture
def test_engine(test_database_url):

    engine = create_async_engine(
        test_database_url,
        poolclass=NullPool,
    )

    yield engine

    asyncio.run(engine.dispose())


@pytest.fixture
def test_session_factory(test_engine):

    return async_sessionmaker(
        bind=test_engine,
        expire_on_commit=False,
    )


@pytest.fixture
def client(test_session_factory):

    app = create_app()

    async def override_get_db():

        async with test_session_factory() as session:

            try:

                yield session

            except Exception:

                await session.rollback()

                raise

    app.dependency_overrides[get_db] = (
        override_get_db
    )

    try:

        with TestClient(app) as test_client:

            yield test_client

    finally:

        app.dependency_overrides.clear()



import re


class FakeTokenizer:

    is_fast = True

    model_max_length = 512

    def num_special_tokens_to_add(
        self,
        pair=False,
    ):
        return 2

    def __call__(
        self,
        text,
        return_offsets_mapping=False,
        **kwargs,
    ):

        matches = list(
            re.finditer(r"\S+", text)
        )

        result = {
            "input_ids": list(range(len(matches)))
        }

        if return_offsets_mapping:

            result["offset_mapping"] = [
                match.span()
                for match in matches
            ]

        return result


@pytest.fixture
def fake_tokenizer():

    return FakeTokenizer()
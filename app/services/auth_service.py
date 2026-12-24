from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from starlette.concurrency import run_in_threadpool

from app.models.user import User

from app.repositories.user import UserRepository

from app.core.security import (
    hash_password,
    verify_password,
    DUMMY_HASH
)


class UserAlreadyExists(Exception):
    pass


class InvalidCredentials(Exception):
    pass


class AuthService:

    def __init__(
        self,
        session: AsyncSession,
    ):

        self.session = session
        self.repository = UserRepository(session)

    async def register(
        self,
        email: str,
        password: str,
    ) -> User:

        normalized_email = email.strip().lower()

        hashed = await run_in_threadpool(
            hash_password,
            password,
        )

        try:

            async with self.session.begin():

                existing = await (
                    self.repository.get_by_email(
                        normalized_email
                    )
                )

                if existing is not None:

                    raise UserAlreadyExists()

                user = await self.repository.create(
                    email=normalized_email,
                    password_hash=hashed,
                )

        except IntegrityError as exc:

            # PostgreSQL unique_violation
            if getattr(
                exc.orig,
                "sqlstate",
                None,
            ) == "23505":

                raise UserAlreadyExists() from exc

            raise

        return user

    async def authenticate(
        self,
        email: str,
        password: str,
    ) -> User:

        normalized_email = email.strip().lower()

        user = await self.repository.get_by_email(
            normalized_email
        )

        stored_hash = (
            user.password_hash
            if user is not None
            else DUMMY_HASH
        )

        valid = await run_in_threadpool(
            verify_password,
            password,
            stored_hash,
        )

        if user is None or not valid:

            raise InvalidCredentials()

        return user
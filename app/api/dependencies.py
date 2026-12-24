from typing import Annotated

from fastapi import (
    Depends,
    HTTPException,
    status,
)

from fastapi.security import OAuth2PasswordBearer

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db

from app.models.user import User
from app.repositories.user import UserRepository

from app.core.security import (
    decode_access_token,
    InvalidAccessToken,
)


oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/api/v1/auth/login",
)


DBSession = Annotated[
    AsyncSession,
    Depends(get_db),
]


def credentials_exception() -> HTTPException:

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid authentication credentials",
        headers={
            "WWW-Authenticate": "Bearer",
        },
    )


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    session: DBSession,
) -> User:

    try:

        user_id = decode_access_token(token)

    except InvalidAccessToken:

        raise credentials_exception()

    repository = UserRepository(session)

    user = await repository.get_by_id(user_id)

    if user is None:

        raise credentials_exception()

    return user


CurrentUser = Annotated[
    User,
    Depends(get_current_user),
]
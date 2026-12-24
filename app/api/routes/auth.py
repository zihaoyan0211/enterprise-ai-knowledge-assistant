from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status,
    Response,
)

from fastapi.security import OAuth2PasswordRequestForm

from app.api.dependencies import (
    DBSession,
    CurrentUser,
)

from app.core.config import get_settings

from app.core.security import create_access_token

from app.schemas.auth import (
    UserRegister,
    UserResponse,
    TokenResponse,
)

from app.services.auth_service import (
    AuthService,
    UserAlreadyExists,
    InvalidCredentials,
)


router = APIRouter(
    prefix="/api/v1/auth",
    tags=["Authentication"],
)


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    payload: UserRegister,
    session: DBSession,
):

    service = AuthService(session)

    try:

        return await service.register(
            email=str(payload.email),
            password=payload.password.get_secret_value(),
        )

    except UserAlreadyExists:

        raise HTTPException(
            status_code=409,
            detail="Email is already registered",
        )


@router.post(
    "/login",
    response_model=TokenResponse,
)
async def login(
    form: Annotated[
        OAuth2PasswordRequestForm,
        Depends(),
    ],
    session: DBSession,
    response: Response,
):

    service = AuthService(session)

    try:

        if (
            len(form.username) > 320
            or len(form.password) > 128
        ):

            raise InvalidCredentials()

        user = await service.authenticate(
            email=form.username,
            password=form.password,
        )

    except InvalidCredentials:

        raise HTTPException(
            status_code=401,
            detail="Incorrect username or password",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )

    token = create_access_token(user.id)

    settings = get_settings()

    response.headers["Cache-Control"] = "no-store"

    response.headers["Pragma"] = "no-cache"

    return TokenResponse(
        access_token=token,
        expires_in=(
            settings.jwt_access_token_expire_minutes
            * 60
        ),
    )


@router.get(
    "/me",
    response_model=UserResponse,
)
async def get_me(
    current_user: CurrentUser,
):

    return current_user
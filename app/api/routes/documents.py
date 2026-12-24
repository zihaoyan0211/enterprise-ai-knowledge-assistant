import uuid

from typing import Annotated

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    UploadFile,
    File,
    status,
)

from app.api.dependencies import (
    DBSession,
    CurrentUser,
)

from app.repositories.document import (
    DocumentRepository,
)

from app.schemas.document import (
    DocumentResponse,
    DocumentDeleteResponse,
)

from app.services.document_service import (
    DocumentService,
    DocumentNotFound,
)

from app.storage.local import UploadRejected


router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"],
)


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    file: Annotated[UploadFile, File()],
    session: DBSession,
    current_user: CurrentUser,
):

    service = DocumentService(session)

    try:

        return await service.upload(
            file=file,
            owner_id=current_user.id,
        )

    except UploadRejected as exc:

        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        )

    finally:

        await file.close()



@router.get(
    "",
    response_model=list[DocumentResponse],
)
async def list_documents(
    session: DBSession,
    current_user: CurrentUser,
    limit: Annotated[
        int,
        Query(ge=1, le=100),
    ] = 20,
    offset: Annotated[
        int,
        Query(ge=0),
    ] = 0,
):

    repository = DocumentRepository(session)

    return await repository.list_by_owner(
        owner_id=current_user.id,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
)
async def get_document(
    document_id: uuid.UUID,
    session: DBSession,
    current_user: CurrentUser,
):

    repository = DocumentRepository(session)

    document = await repository.get_owned_document(
        document_id=document_id,
        owner_id=current_user.id,
    )

    if document is None:

        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )

    return document


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def delete_document(
    document_id: uuid.UUID,
    session: DBSession,
    current_user: CurrentUser,
):

    service = DocumentService(session)

    try:

        document = await service.request_delete(
            document_id=document_id,
            owner_id=current_user.id,
        )

        return DocumentDeleteResponse(
            document_id=document_id,
            status=document.status,
        )

    except DocumentNotFound:

        raise HTTPException(
            status_code=404,
            detail="Document not found",
        )
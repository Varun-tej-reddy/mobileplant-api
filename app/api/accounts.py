from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.accounts import Login, Registration, Session
from app.schemas import HistoryEntry
from app.services.store import DuplicateAccount, Store

router = APIRouter(prefix="/api/v1", tags=["Account"])
Bearer = Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]


def require_store(request: Request) -> Store:
    store = request.app.state.store
    if store is None:
        raise HTTPException(503, "Accounts require the local MySQL configuration.")
    return store


Database = Annotated[Store, Depends(require_store)]


def authorized_user(request: Request, auth: Bearer) -> int | None:
    store = request.app.state.store
    if store is None and auth is None:
        return None  # Standalone inference without the account service.
    if store is None:
        raise HTTPException(503, "Account service unavailable.")
    owner = store.owner(auth.credentials) if auth else None
    if owner is None:
        raise HTTPException(401, "Sign in to continue.")
    return owner


Owner = Annotated[int | None, Depends(authorized_user)]


@router.post("/auth/register", status_code=201)
def register(data: Registration, store: Database) -> Session:
    try:
        return store.register(data)
    except DuplicateAccount as exc:
        raise HTTPException(409, "This username or Gmail address is already in use.") from exc


@router.post("/auth/login")
def login(data: Login, store: Database) -> Session:
    session = store.login(data)
    if session is None:
        raise HTTPException(401, "Check your username or Gmail address and password.")
    return session


@router.post("/auth/logout", status_code=204)
def logout(store: Database, auth: Bearer):
    if auth:
        store.logout(auth.credentials)


@router.get("/history")
def history(
    store: Database,
    owner: Owner,
    before: Annotated[int | None, Query(gt=0)] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 15,
) -> list[HistoryEntry]:
    return store.history(owner, before, limit)

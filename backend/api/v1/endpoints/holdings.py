from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from core.database import get_db
from core.security import get_current_user_id
from schemas.holding import HoldingCreate, HoldingRead, HoldingUpdate
from services.holding_service import (
    HoldingNotFoundError,
    HoldingValidationError,
    create_holding,
    delete_holding,
    get_holding,
    get_holdings,
    update_holding,
)


router = APIRouter(prefix="/holdings", tags=["Holdings"])


@router.post(
    "/",
    response_model=HoldingRead,
    status_code=status.HTTP_201_CREATED,
    summary="Add a holding",
    description="Create a holding for the authenticated user.",
    responses={201: {"description": "Created holding"}},
)
def create_user_holding(
    data: HoldingCreate,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    try:
        return create_holding(
            db,
            user_id,
            asset_code=data.asset_code,
            asset_class=data.asset_class,
            instrument_name=data.instrument_name,
            quantity=data.quantity,
            purchase_value=data.purchase_value,
            current_value=data.current_value,
        )
    except HoldingValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/", response_model=list[HoldingRead], summary="List holdings")
def list_user_holdings(
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    return get_holdings(db, user_id)


@router.get("/{holding_id}", response_model=HoldingRead, summary="Get a holding")
def get_user_holding(
    holding_id: int,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    holding = get_holding(db, user_id, holding_id)
    if holding is None:
        raise HTTPException(status_code=404, detail="Holding not found")
    return holding


@router.put("/{holding_id}", response_model=HoldingRead, summary="Update a holding")
def update_user_holding(
    holding_id: int,
    data: HoldingUpdate,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    try:
        return update_holding(
            db,
            user_id,
            holding_id,
            data.model_dump(exclude_unset=True),
        )
    except HoldingNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Holding not found") from exc
    except HoldingValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete(
    "/{holding_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a holding",
)
def delete_user_holding(
    holding_id: int,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    try:
        delete_holding(db, user_id, holding_id)
    except HoldingNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Holding not found") from exc
    except HoldingValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)

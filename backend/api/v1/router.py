from fastapi import APIRouter

from api.v1.endpoints.auth import router as auth_router
from api.v1.endpoints.users import router as users_router
from api.v1.endpoints.risk_profiles import router as risk_profiles_router
from api.v1.endpoints.goals import router as goals_router
from api.v1.endpoints.holdings import router as holdings_router
from api.v1.endpoints.portfolios import router as portfolios_router
from api.v1.endpoints.analytics import router as analytics_router
from api.v1.endpoints.mlops import router as mlops_router


api_router = APIRouter()

api_router.include_router(users_router)
api_router.include_router(auth_router)
api_router.include_router(risk_profiles_router)
api_router.include_router(goals_router)
api_router.include_router(holdings_router)
api_router.include_router(portfolios_router)
api_router.include_router(analytics_router)
api_router.include_router(mlops_router)

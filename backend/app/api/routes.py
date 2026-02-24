"""
FastAPI Routes for Aquila Stock Intelligence API

Inga dhaan ellaa REST + WebSocket endpoints irukku: predictions,
risk analysis, explainability, and live market data.
"""

import asyncio
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from loguru import logger

from ..core.config import settings
from ..services.explanation_service import ExplanationService
from ..services.prediction_service import PredictionService
from ..services.risk_service import RiskService
from .schemas import (
    BacktestRequest,
    BacktestResponse,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    PredictionWithExplanation,
    RiskRequest,
    RiskResponse,
)

router = APIRouter()

# Lazy singletons — first request varum bodhu dhaan instantiate aagum
prediction_service: PredictionService | None = None
risk_service: RiskService | None = None
explanation_service: ExplanationService | None = None

# Uptime track panna server start time
startup_time = datetime.utcnow()


def get_prediction_service() -> PredictionService:
    """Dependency injection for prediction service"""
    global prediction_service
    if prediction_service is None:
        prediction_service = PredictionService()
    return prediction_service


def get_risk_service() -> RiskService:
    """Dependency injection for risk service"""
    global risk_service
    if risk_service is None:
        risk_service = RiskService()
    return risk_service


def get_explanation_service() -> ExplanationService:
    """Dependency injection for explanation service"""
    global explanation_service
    if explanation_service is None:
        explanation_service = ExplanationService()
    return explanation_service


# --- Health Check ---

@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Quick pulse check to see if the API and ML models are ready."""
    uptime = (datetime.utcnow() - startup_time).total_seconds()
    
    models_loaded = prediction_service is not None and prediction_service.is_ready()
    
    # TODO: Redis ping check podanum — ippo local dev la optional-a vechirukkom
    redis_connected = False
    
    return HealthResponse(
        status="healthy" if models_loaded else "degraded",
        version=settings.APP_VERSION,
        models_loaded=models_loaded,
        redis_connected=redis_connected,
        uptime_seconds=uptime,
        timestamp=datetime.utcnow()
    )


# --- Predictions ---

@router.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_stock(
    request: PredictionRequest,
    service: PredictionService = Depends(get_prediction_service)
) -> PredictionResponse:
    """
    Runs the Transformer + LSTM ensemble to forecast prices for the given ticker.
    """
    try:
        logger.info(f"Prediction request for {request.symbol} ({request.market})")
        
        result = await service.predict(
            symbol=request.symbol,
            market=request.market.value,
            timeframe=request.timeframe.value
        )
        
        return PredictionResponse(**result)
        
    except ValueError as e:
        logger.warning(f"Invalid symbol: {request.symbol} - {e!s}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction failed for {request.symbol}: {e!s}")
        raise HTTPException(status_code=500, detail="Prediction service error")


@router.post("/predict/explain", response_model=PredictionWithExplanation, tags=["Predictions"])
async def predict_with_explanation(
    request: PredictionRequest,
    service: PredictionService = Depends(get_prediction_service)
) -> PredictionWithExplanation:
    """Forecast plus feature importance & attention weights — summa black-box maari illama."""
    try:
        result = await service.predict_with_explanation(
            symbol=request.symbol,
            market=request.market.value,
            timeframe=request.timeframe.value
        )
        return PredictionWithExplanation(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Explained prediction failed: {e!s}")
        raise HTTPException(status_code=500, detail="Explanation service error")


# --- Risk Analysis ---

@router.post("/risk", response_model=RiskResponse, tags=["Risk Analysis"])
async def analyze_risk(
    request: RiskRequest,
    service: RiskService = Depends(get_risk_service)
) -> RiskResponse:
    """Crunches VaR, Sharpe, Sortino, max drawdown, and spits out a risk rating."""
    try:
        logger.info(f"Risk analysis request for {request.symbol}")
        
        result = await service.analyze_risk(
            symbol=request.symbol,
            market=request.market.value,
            lookback_days=request.lookback_days,
            var_confidence=request.var_confidence
        )
        
        return RiskResponse(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Risk analysis failed for {request.symbol}: {e!s}")
        raise HTTPException(status_code=500, detail="Risk analysis error")


# --- Explainability (XAI) ---

@router.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
async def explain_prediction(
    request: ExplainRequest,
    service: ExplanationService = Depends(get_explanation_service)
) -> ExplainResponse:
    """Breaks down *why* the model picked this direction using SHAP + plain English."""
    try:
        logger.info(f"Explanation request for {request.symbol}")
        
        result = await service.explain(
            symbol=request.symbol,
            market=request.market.value,
            num_features=request.num_features
        )
        
        return ExplainResponse(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Explanation failed for {request.symbol}: {e!s}")
        raise HTTPException(status_code=500, detail="Explanation service error")


# --- Backtesting ---

@router.post("/backtest", response_model=BacktestResponse, tags=["Backtesting"])
async def run_backtest(request: BacktestRequest) -> BacktestResponse:
    """Historical strategy simulation — past data la namma model eppadi perform pannuchu nu paakalam."""
    try:
        from ..services.backtest_service import BacktestService
        
        backtest_service = BacktestService()
        result = await backtest_service.run_backtest(
            symbol=request.symbol,
            start_date=request.start_date,
            end_date=request.end_date,
            initial_capital=request.initial_capital,
            position_size=request.position_size
        )
        
        return BacktestResponse(**result)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Backtest failed: {e!s}")
        raise HTTPException(status_code=500, detail="Backtest service error")


# --- WebSocket Streaming ---

@router.websocket("/stream/{symbol}")
async def stream_predictions(websocket: WebSocket, symbol: str):
    """Pushes fresh predictions every 5 seconds over WebSocket."""
    await websocket.accept()
    logger.info(f"WebSocket connection opened for {symbol}")
    
    try:
        service = get_prediction_service()
        
        while True:
            # Get latest prediction
            try:
                result = await service.get_streaming_prediction(symbol.upper())
                await websocket.send_json(result)
            except Exception as e:
                logger.warning(f"Streaming error for {symbol}: {e!s}")
                await websocket.send_json({
                    "error": str(e),
                    "symbol": symbol
                })
            
            # 5s gap podhum, illana yfinance rate limit adikkum
            await asyncio.sleep(5)
            
    except WebSocketDisconnect:
        logger.info(f"WebSocket connection closed for {symbol}")
    except Exception as e:
        logger.error(f"WebSocket error for {symbol}: {e!s}")
        await websocket.close()


# --- Batch Predictions ---

@router.post("/predict/batch", tags=["Predictions"])
async def batch_predict(
    symbols: list[str],
    service: PredictionService = Depends(get_prediction_service)
):
    """Run predictions for a whole watchlist in parallel."""
    try:
        results = await service.batch_predict(symbols)
        return JSONResponse(content={"predictions": results})
    except Exception as e:
        logger.error(f"Batch prediction failed: {e!s}")
        raise HTTPException(status_code=500, detail="Batch prediction error")


# --- Market Summary & Stock Data (yfinance) ---

@router.get("/market/summary", tags=["Market"])
async def get_market_summary():
    """Fetches a quick snapshot of US, BSE, and NSE indices."""
    try:
        from ..services.stock_data_service import stock_data_service
        
        indices_data = {}
        for market in ['US', 'BSE', 'NSE']:
            try:
                idx = stock_data_service.get_index_data(market)
                indices_data[market] = idx
            except Exception as exc:
                # Oru market fail aanalum matha indices load aagattum
                logger.warning(f"Skipping index {market}: {exc}")
        
        return {
            "status": "Market Open",
            "indices": indices_data,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as exc:
        logger.error(f"Market summary failed: {exc}")
        raise HTTPException(status_code=500, detail="Market data error")


# --- Stock Data Endpoints ---

@router.get("/stock/{symbol}", tags=["Stock Data"])
async def get_stock_data(symbol: str, market: str = "US"):
    """Live quote lookup via yfinance (supports US, BSE, NSE, LSE, etc.)."""
    try:
        from ..services.stock_data_service import stock_data_service
        
        data = stock_data_service.get_stock_data(symbol, market)
        return data
        
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error fetching stock data: {e!s}")
        raise HTTPException(status_code=500, detail="Stock data service error")


@router.get("/stock/{symbol}/history", tags=["Stock Data"])
async def get_stock_history(symbol: str, market: str = "US", days: int = 30):
    """Daily OHLCV history — idhukku mela days ketta 1 year-la cap panniduvom."""
    try:
        from ..services.stock_data_service import stock_data_service
        
        days = min(days, 365)  # 1 year max, romba periya payload vendaam
        data = stock_data_service.get_historical_data(symbol, market, days)
        return {"symbol": symbol, "market": market, "history": data}
        
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error fetching historical data: {e!s}")
        raise HTTPException(status_code=500, detail="Historical data service error")


@router.post("/stock/watchlist", tags=["Stock Data"])
async def get_watchlist_data(symbols: list[str], market: str = "US"):
    """Bulk fetch quotes for the dashboard watchlist."""
    try:
        from ..services.stock_data_service import stock_data_service
        
        data = stock_data_service.get_watchlist_data(symbols, market)
        return {"market": market, "stocks": data}
        
    except Exception as e:
        logger.error(f"Error fetching watchlist data: {e!s}")
        raise HTTPException(status_code=500, detail="Watchlist service error")


@router.get("/index/{market}", tags=["Stock Data"])
async def get_index_data(market: str = "US"):
    """Fetch benchmark index (S&P 500, SENSEX, NIFTY, FTSE, etc.) for a market."""
    try:
        from ..services.stock_data_service import stock_data_service
        
        data = stock_data_service.get_index_data(market)
        return data
        
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error fetching index data: {e!s}")
        raise HTTPException(status_code=500, detail="Index data service error")


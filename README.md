# Aquila - AI-Powered Global Stock Market Intelligence Platform

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109+-green.svg)](https://fastapi.tiangolo.com/)
[![Next.js 14](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org/)

## Overview

Aquila is an institutional-grade AI platform that combines **Transformer-based attention mechanisms** with **LSTM neural networks** to deliver real-time, explainable stock market predictions with comprehensive risk analytics.

### Key Features

- **Multi-Model Ensemble**: Transformer + LSTM fusion for robust predictions
- **Explainable AI**: SHAP-powered feature importance & attention visualization
- **Institutional Risk Metrics**: VaR, Sharpe ratio, max drawdown, volatility forecasting
- **Live Market Data**: Real-time streaming with WebSocket support
- **Quant Backtesting**: Walk-forward validation with transaction cost modeling
- **Modern Dashboard**: Next.js 14 with dark mode & glassmorphism UI

## Project Structure

```
aquila/
├── backend/              # FastAPI ML Service
│   ├── app/
│   │   ├── main.py       # Application entrypoint
│   │   ├── models/       # PyTorch model classes
│   │   ├── services/     # Business logic
│   │   ├── api/          # REST endpoints
│   │   └── core/         # Config, utilities
│   ├── requirements.txt
│   └── Dockerfile
├── ml/                   # Training Pipeline
│   ├── data_ingestion.py
│   ├── feature_engineering.py
│   ├── train_transformer.py
│   ├── train_lstm.py
│   └── evaluation.py
├── quant/                # Quant & Risk Engine
│   ├── risk_metrics.py
│   ├── backtesting_engine.py
│   └── streaming_engine.py
├── explainability/       # XAI Components
│   ├── shap_explainer.py
│   └── attention_viz.py
├── frontend/             # Next.js 14 Dashboard
├── docker/               # Docker configs
├── .github/workflows/    # CI/CD
└── docs/                 # Documentation
```

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- Docker (optional)

### Backend Setup

```bash
cd backend
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

### Docker Setup

```bash
docker-compose up -d
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service health check |
| `/predict` | POST | Stock price predictions |
| `/explain` | POST | Feature importance analysis |
| `/risk` | POST | Risk metrics calculation |
| `/stream/{symbol}` | WS | Live market data stream |

## ML Models

### Transformer Model
- Multi-head self-attention (8 heads)
- Positional encoding for temporal awareness
- Input: (batch, 60 timesteps, 32 features)
- Specialized for long-term pattern recognition

### LSTM Model
- Bidirectional 2-layer architecture
- Dropout regularization
- Input: (batch, 30 timesteps, 32 features)
- Optimized for short-term momentum

### Ensemble
- Learned confidence-weighted fusion
- Dynamic model selection based on market regime

##  Risk Metrics

- **Value at Risk (VaR)**: Historical & Parametric
- **Sharpe Ratio**: Risk-adjusted returns
- **Sortino Ratio**: Downside-focused performance
- **Max Drawdown**: Peak-to-trough decline
- **Volatility Forecast**: GARCH-inspired predictions

##  Environment Variables

```env
# Backend
ALPHA_VANTAGE_API_KEY=your_key_here
MODEL_PATH=./models
REDIS_URL=redis://localhost:6379

# Frontend
NEXT_PUBLIC_API_URL=http://localhost:8000
```



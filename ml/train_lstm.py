"""
LSTM Model Training Script

Training pipeline for the StockLSTM model with momentum-focused
loss functions and proper sequence handling.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from loguru import logger
from tqdm import tqdm
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.app.models.lstm_model import StockLSTM, create_lstm_model
from data_ingestion import DataIngestion
from feature_engineering import FeatureEngineering


class LSTMTrainer:
    """
    Training class for StockLSTM model.
    
    Specialized for short-term momentum prediction with:
    - Momentum-focused loss function
    - Directional accuracy emphasis
    - Volatility-aware training
    """
    
    def __init__(
        self,
        model: Optional[StockLSTM] = None,
        device: str = "auto",
        learning_rate: float = 5e-4,
        weight_decay: float = 1e-5,
        batch_size: int = 64,
        num_epochs: int = 100,
        patience: int = 15,
        save_dir: str = "./models",
        sequence_length: int = 30  # LSTM uses shorter sequences
    ):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Using device: {self.device}")
        
        self.sequence_length = sequence_length
        
        if model is None:
            self.model = create_lstm_model(device=self.device)
        else:
            self.model = model.to(self.device)
        
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.patience = patience
        
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-7
        )
        
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_mae": [],
            "val_mae": [],
            "train_dir_acc": [],
            "val_dir_acc": [],
            "learning_rate": []
        }
    
    def momentum_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        confidence: torch.Tensor,
        volatility: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Momentum-focused loss function.
        
        Emphasizes:
        1. Directional accuracy (whether prediction matches actual direction)
        2. Magnitude of correct predictions
        3. Confidence calibration
        """
        # Base MSE loss
        mse = self.mse_loss(predictions, targets)
        
        # Check if we at least got the up/down direction right
        pred_direction = torch.sign(predictions)
        actual_direction = torch.sign(targets)
        direction_match = (pred_direction == actual_direction).float()
        
        # Thappu direction pona konjam extra adi kudukanum
        direction_penalty = (1 - direction_match) * torch.abs(predictions - targets)
        direction_loss = direction_penalty.mean()
        
        # Day-1 matters most for short-term momentum, so weight it 2x
        first_step_weight = 2.0
        first_step_loss = self.mse_loss(predictions[:, 0], targets[:, 0]) * first_step_weight
        
        # Keep confidence honest when errors spike
        errors = torch.abs(predictions - targets).mean(dim=-1, keepdim=True)
        confidence_penalty = (confidence * errors).mean()
        
        # Blend all four terms together
        total_loss = (
            0.4 * mse +
            0.3 * direction_loss +
            0.2 * first_step_loss +
            0.1 * confidence_penalty
        )
        
        return total_loss
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0
        total_mae = 0
        correct_directions = 0
        total_samples = 0
        num_batches = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            
            predictions, confidence, volatility = self.model(X_batch, return_volatility=True)
            
            loss = self.momentum_loss(predictions, y_batch, confidence, volatility)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            self.optimizer.step()
            
            total_loss += loss.item()
            total_mae += self.mae_loss(predictions, y_batch).item()
            
            # Track how often we nailed tomorrow's direction
            pred_dir = (predictions[:, 0] > 0).float()
            actual_dir = (y_batch[:, 0] > 0).float()
            correct_directions += (pred_dir == actual_dir).sum().item()
            total_samples += len(y_batch)
            
            num_batches += 1
        
        return {
            "loss": total_loss / num_batches,
            "mae": total_mae / num_batches,
            "direction_accuracy": correct_directions / total_samples
        }
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        
        total_loss = 0
        total_mae = 0
        correct_directions = 0
        total_samples = 0
        num_batches = 0
        
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            predictions, confidence, volatility = self.model(X_batch, return_volatility=True)
            
            loss = self.momentum_loss(predictions, y_batch, confidence, volatility)
            
            total_loss += loss.item()
            total_mae += self.mae_loss(predictions, y_batch).item()
            
            pred_dir = (predictions[:, 0] > 0).float()
            actual_dir = (y_batch[:, 0] > 0).float()
            correct_directions += (pred_dir == actual_dir).sum().item()
            total_samples += len(y_batch)
            
            num_batches += 1
        
        return {
            "loss": total_loss / num_batches,
            "mae": total_mae / num_batches,
            "direction_accuracy": correct_directions / total_samples
        }
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> Dict[str, List[float]]:
        """Train the model"""
        # LSTM only needs the recent window (30 days), trim longer sequences
        if X_train.shape[1] > self.sequence_length:
            X_train = X_train[:, -self.sequence_length:, :]
            X_val = X_val[:, -self.sequence_length:, :]
        
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val),
            torch.FloatTensor(y_val)
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        logger.info(f"Training: {len(X_train)} samples, Validation: {len(X_val)} samples")
        logger.info(f"Sequence length: {X_train.shape[1]}, Features: {X_train.shape[2]}")
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.num_epochs):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)
            
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_mae"].append(train_metrics["mae"])
            self.history["val_mae"].append(val_metrics["mae"])
            self.history["train_dir_acc"].append(train_metrics["direction_accuracy"])
            self.history["val_dir_acc"].append(val_metrics["direction_accuracy"])
            self.history["learning_rate"].append(current_lr)
            
            logger.info(
                f"Epoch {epoch+1}/{self.num_epochs} | "
                f"Loss: {train_metrics['loss']:.6f}/{val_metrics['loss']:.6f} | "
                f"MAE: {val_metrics['mae']:.6f} | "
                f"Dir: {val_metrics['direction_accuracy']:.4f} | "
                f"LR: {current_lr:.2e}"
            )
            
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
                logger.info(f"  → Best model saved")
            else:
                patience_counter += 1
            
            if patience_counter >= self.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        return self.history
    
    def save_model(self, name: str = "lstm_model"):
        """Save model and history"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        model_path = self.save_dir / f"{name}_{timestamp}.pt"
        torch.save(self.model.state_dict(), model_path)
        
        latest_path = self.save_dir / f"{name}.pt"
        torch.save(self.model.state_dict(), latest_path)
        
        history_path = self.save_dir / f"{name}_history_{timestamp}.json"
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        logger.info(f"Model saved to {model_path}")
        return model_path


def main():
    """Main LSTM training function"""
    logger.info("="*60)
    logger.info("LSTM Model Training")
    logger.info("="*60)
    
    print("\n📊 Preparing training data...")
    
    ingestion = DataIngestion(data_dir="./data")
    fe = FeatureEngineering()
    
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "JPM", "V", "MA"]
    
    all_X = []
    all_y = []
    
    for symbol in tqdm(symbols, desc="Processing symbols"):
        try:
            df = ingestion.fetch_single_symbol(symbol, period="3y")
            if df is not None and len(df) > 100:
                df_features = fe.calculate_all_features(df)
                X, y = fe.prepare_sequences(df_features)
                
                if len(X) > 0:
                    all_X.append(X)
                    all_y.append(y)
        except Exception as e:
            logger.warning(f"Skipping {symbol}: {str(e)}")
    
    if not all_X:
        logger.error("No training data available")
        return
    
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    
    mask = ~np.isnan(X).any(axis=(1, 2)) & ~np.isnan(y).any(axis=1)
    X = X[mask]
    y = y[mask]
    
    logger.info(f"Total samples: {len(X)}")
    
    if X.shape[2] < 32:
        padding = np.zeros((X.shape[0], X.shape[1], 32 - X.shape[2]))
        X = np.concatenate([X, padding], axis=2)
    elif X.shape[2] > 32:
        X = X[:, :, :32]
    
    train_size = int(0.8 * len(X))
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    
    print("\n🚀 Starting LSTM training...")
    trainer = LSTMTrainer(
        learning_rate=5e-4,
        batch_size=64,
        num_epochs=50,
        patience=10,
        sequence_length=30
    )
    
    history = trainer.train(X_train, y_train, X_val, y_val)
    
    print("\n💾 Saving model...")
    trainer.save_model("lstm_model")
    
    print("\n✅ LSTM Training complete!")


if __name__ == "__main__":
    main()

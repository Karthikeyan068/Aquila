"""
Transformer Model Training Script

Complete training pipeline for the StockTransformer model with:
- Walk-forward cross-validation
- Learning rate scheduling
- Early stopping
- Model checkpointing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from loguru import logger
from tqdm import tqdm
import json

# Set up parent path so local imports don't throw a fit
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.app.models.transformer_model import StockTransformer, create_transformer_model
from data_ingestion import DataIngestion
from feature_engineering import FeatureEngineering


class TransformerTrainer:
    """
    Training class for StockTransformer model.
    
    Features:
    - Walk-forward cross-validation
    - Custom loss functions
    - Learning rate scheduling
    - Early stopping
    - Comprehensive metrics logging
    """
    
    def __init__(
        self,
        model: Optional[StockTransformer] = None,
        device: str = "auto",
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        batch_size: int = 32,
        num_epochs: int = 100,
        patience: int = 15,
        save_dir: str = "./models"
    ):
        # Pick GPU if available, illa na CPU dhaan gathi
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        logger.info(f"Using device: {self.device}")
        
        # Spin up a fresh Transformer or reuse whatever was passed in
        if model is None:
            self.model = create_transformer_model(device=self.device)
        else:
            self.model = model.to(self.device)
        
        # Hyperparams - tweak carefully, romba perusa vecha GPU sethurum
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.patience = patience
        
        # Where checkpoints live
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # AdamW behaves way better than plain Adam with weight decay
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Drop LR gently if val loss plateaus for 5 epochs
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
        
        # Losses for training & tracking
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        
        # Keep track of how things went each epoch
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_mae": [],
            "val_mae": [],
            "learning_rate": []
        }
    
    def custom_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        confidence: torch.Tensor
    ) -> torch.Tensor:
        """
        Custom loss function combining MSE with confidence weighting.
        
        Loss = MSE + λ * confidence_penalty
        
        Where confidence_penalty encourages the model to be less
        confident when predictions are wrong.
        """
        # Plain MSE takes care of raw price/return error
        mse = self.mse_loss(predictions, targets)
        
        # Check how far off we actually were on average
        errors = torch.abs(predictions - targets).mean(dim=-1, keepdim=True)
        
        # Confidence over-smart-a irukka koodadhu: wrong prediction-ku high confidence kodutha penalty!
        confidence_penalty = (confidence * errors).mean()
        
        # Mix both together with a gentle penalty weight
        total_loss = mse + 0.1 * confidence_penalty
        
        return total_loss
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0
        total_mae = 0
        num_batches = 0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward pass + zero out stale grads first
            self.optimizer.zero_grad()
            predictions, confidence = self.model(X_batch)
            
            # Loss check pannuvom
            loss = self.custom_loss(predictions, y_batch, confidence)
            
            # Backprop
            loss.backward()
            
            # Clip gradients so one crazy candle doesn't blow up the weights
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Accumulate running stats
            total_loss += loss.item()
            total_mae += self.mae_loss(predictions, y_batch).item()
            num_batches += 1
        
        return {
            "loss": total_loss / num_batches,
            "mae": total_mae / num_batches
        }
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        
        total_loss = 0
        total_mae = 0
        num_batches = 0
        
        all_predictions = []
        all_targets = []
        all_confidences = []
        
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            predictions, confidence = self.model(X_batch)
            
            loss = self.custom_loss(predictions, y_batch, confidence)
            
            total_loss += loss.item()
            total_mae += self.mae_loss(predictions, y_batch).item()
            num_batches += 1
            
            all_predictions.append(predictions.cpu())
            all_targets.append(y_batch.cpu())
            all_confidences.append(confidence.cpu())
        
        # Calculate directional accuracy
        predictions = torch.cat(all_predictions)
        targets = torch.cat(all_targets)
        
        # Day-1 direction check (up or down correctly guessed-a nu paapom)
        pred_direction = (predictions[:, 0] > 0).float()
        actual_direction = (targets[:, 0] > 0).float()
        direction_acc = (pred_direction == actual_direction).float().mean().item()
        
        return {
            "loss": total_loss / num_batches,
            "mae": total_mae / num_batches,
            "direction_accuracy": direction_acc
        }
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> Dict[str, List[float]]:
        """
        Train the model with validation.
        
        Args:
            X_train: Training features (samples, seq_len, features)
            y_train: Training targets (samples, horizon)
            X_val: Validation features
            y_val: Validation targets
            
        Returns:
            Training history
        """
        # Create data loaders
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
        
        logger.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        # Early stopping state so we don't overfit into oblivion
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        # Main epoch loop - inga dhaan real training nadakkum
        for epoch in range(self.num_epochs):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate(val_loader)
            
            # Let scheduler peek at val loss
            self.scheduler.step(val_metrics["loss"])
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Save epoch numbers for plotting later
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["train_mae"].append(train_metrics["mae"])
            self.history["val_mae"].append(val_metrics["mae"])
            self.history["learning_rate"].append(current_lr)
            
            # Print progress
            logger.info(
                f"Epoch {epoch+1}/{self.num_epochs} | "
                f"Train Loss: {train_metrics['loss']:.6f} | "
                f"Val Loss: {val_metrics['loss']:.6f} | "
                f"Val MAE: {val_metrics['mae']:.6f} | "
                f"Dir Acc: {val_metrics['direction_accuracy']:.4f} | "
                f"LR: {current_lr:.2e}"
            )
            
            # Keep a snapshot whenever validation improves
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
                logger.info(f"  → New best model (val_loss: {best_val_loss:.6f})")
            else:
                patience_counter += 1
            
            # Val loss improve aagala na podhum, stop pannidalam
            if patience_counter >= self.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Roll back to the best checkpoint before returning
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            logger.info(f"Restored best model with val_loss: {best_val_loss:.6f}")
        
        return self.history
    
    def walk_forward_train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int = 5,
        train_ratio: float = 0.7
    ) -> List[Dict[str, float]]:
        """
        Walk-forward cross-validation training.
        
        Each split trains on historical data and validates on
        the subsequent period, simulating real trading conditions.
        """
        n_samples = len(X)
        split_size = n_samples // n_splits
        
        results = []
        
        for i in range(n_splits):
            logger.info(f"\n{'='*50}")
            logger.info(f"Walk-Forward Split {i+1}/{n_splits}")
            logger.info(f"{'='*50}")
            
            # Define split boundaries
            train_end = int((i + 1) * split_size * train_ratio)
            val_start = train_end
            val_end = min((i + 1) * split_size, n_samples)
            
            if val_start >= val_end:
                continue
            
            # Get data for this split
            X_train = X[:train_end]
            y_train = y[:train_end]
            X_val = X[val_start:val_end]
            y_val = y[val_start:val_end]
            
            logger.info(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples")
            
            # Reset model for each split
            self.model = create_transformer_model(device=self.device)
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )
            
            # Train
            history = self.train(X_train, y_train, X_val, y_val)
            
            # Final validation metrics
            val_dataset = TensorDataset(
                torch.FloatTensor(X_val),
                torch.FloatTensor(y_val)
            )
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
            final_metrics = self.validate(val_loader)
            
            results.append({
                "split": i + 1,
                "train_samples": len(X_train),
                "val_samples": len(X_val),
                **final_metrics
            })
        
        # Log summary
        logger.info("\n" + "="*50)
        logger.info("Walk-Forward Summary")
        logger.info("="*50)
        
        avg_loss = np.mean([r["loss"] for r in results])
        avg_mae = np.mean([r["mae"] for r in results])
        avg_acc = np.mean([r["direction_accuracy"] for r in results])
        
        logger.info(f"Average Val Loss: {avg_loss:.6f}")
        logger.info(f"Average Val MAE: {avg_mae:.6f}")
        logger.info(f"Average Direction Accuracy: {avg_acc:.4f}")
        
        return results
    
    def save_model(self, name: str = "transformer_model"):
        """Save model and training history"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save model
        model_path = self.save_dir / f"{name}_{timestamp}.pt"
        torch.save(self.model.state_dict(), model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Save latest (for easy loading)
        latest_path = self.save_dir / f"{name}.pt"
        torch.save(self.model.state_dict(), latest_path)
        
        # Save history
        history_path = self.save_dir / f"{name}_history_{timestamp}.json"
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        return model_path


def main():
    """Main training function"""
    logger.info("="*60)
    logger.info("Transformer Model Training")
    logger.info("="*60)
    
    # Data preparation
    print("\n📊 Preparing training data...")
    
    ingestion = DataIngestion(data_dir="./data")
    fe = FeatureEngineering()
    
    # Pull 3 years of data across some liquid large-cap tickers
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
    
    # Stack all tickers together
    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    
    # Drop any windows with NaNs (rolling indicators always leave a few at the start)
    mask = ~np.isnan(X).any(axis=(1, 2)) & ~np.isnan(y).any(axis=1)
    X = X[mask]
    y = y[mask]
    
    logger.info(f"Total samples: {len(X)}")
    logger.info(f"Feature shape: {X.shape}")
    logger.info(f"Target shape: {y.shape}")
    
    # Make sure feature count matches the 32 the model expects (pad or trim)
    if X.shape[2] < 32:
        padding = np.zeros((X.shape[0], X.shape[1], 32 - X.shape[2]))
        X = np.concatenate([X, padding], axis=2)
    elif X.shape[2] > 32:
        X = X[:, :, :32]
    
    # Chronological 80/20 split (no random shuffle here, time leakage aagidum!)
    train_size = int(0.8 * len(X))
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    
    # Fire up the trainer and let it cook
    print("\n🚀 Starting training...")
    trainer = TransformerTrainer(
        learning_rate=1e-4,
        batch_size=64,
        num_epochs=50,
        patience=10
    )
    
    # Train
    history = trainer.train(X_train, y_train, X_val, y_val)
    
    # Save model
    print("\n💾 Saving model...")
    trainer.save_model("transformer_model")
    
    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()

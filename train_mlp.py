

import argparse
import os
import random
import warnings
from copy import deepcopy
# import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------
# Utility: reproducibility
# ---------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # for reproducibility (may slow down)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ---------------------------
# MLP model
# ---------------------------
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_sizes=(32,16,8), dropout=0.3):
        super().__init__()
        layers = []
        in_dim = input_dim
        for i, h in enumerate(hidden_sizes):
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU(inplace=True))
            # apply dropout after first hidden layer at least
            if dropout and i >= 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))  # output
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)  # returns shape (batch,)

# ---------------------------
# Training & evaluation helpers
# ---------------------------
def train_one_epoch(model, opt, loss_fn, loader, device):
    model.train()
    running_loss = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        opt.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        opt.step()
        running_loss += loss.item() * xb.size(0)
        n += xb.size(0)
    return running_loss / n if n else 0.0

def evaluate(model, loss_fn, loader, device):
    model.eval()
    preds = []
    truths = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            out = model(xb)
            preds.append(out.cpu().numpy())
            truths.append(yb.numpy())
    if len(preds) == 0:
        return None, None, {}
    preds = np.concatenate(preds, axis=0)
    truths = np.concatenate(truths, axis=0)
    mse = mean_squared_error(truths, preds)
    mae = mean_absolute_error(truths, preds)
    r2 = r2_score(truths, preds)
    return preds, truths, {"mse": mse, "mae": mae, "r2": r2}

# ---------------------------
# Main
# ---------------------------
def main(args):
    set_seed(args.seed)

    # Load CSV
    if not os.path.exists(args.csv):
        raise SystemExit(f"CSV file not found: {args.csv}")

    df = pd.read_csv(args.csv)
    print(f"Loaded {args.csv} with shape {df.shape}")

    # Detect target column
    target_col = args.target
    if target_col is None:
        # heuristics
        candidates = [c for c in df.columns if any(k in c.lower() for k in ('yield','ctv','strength'))]
        if candidates:
            target_col = candidates[0]
            print(f"Auto-detected target column: {target_col}")
        else:
            # fallback - last column
            target_col = df.columns[-1]
            print(f"No obvious target name found. Falling back to last column as target: {target_col}")

    # Features = all columns except target (assume no composition/raw col present)
    feature_cols = [c for c in df.columns if c != target_col]
    print(f"Feature columns (N={len(feature_cols)}): {feature_cols[:20]}{'...' if len(feature_cols)>20 else ''}")

    # Prepare X, y
    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.float32)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()

    # Simple sanity checks
    assert X.shape[0] == y.shape[0], "Number of rows mismatch between X and y"
    n_samples, n_features = X.shape
    print(f"Samples: {n_samples}, Features: {n_features}")

    
    baseline_mae = np.mean(np.abs(y - np.mean(y)))
    print(f"Baseline (mean predictor) MAE = {baseline_mae:.4f}")

    # Linear regression baseline (5-fold CV)
    print("Evaluating LinearRegression baseline (5-fold CV)...")
    lr = LinearRegression()
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    lr_maes = []
    lr_r2s = []
    for train_idx, test_idx in kf.split(X):
        lr.fit(X[train_idx], y[train_idx])
        preds = lr.predict(X[test_idx])
        lr_maes.append(mean_absolute_error(y[test_idx], preds))
        lr_r2s.append(r2_score(y[test_idx], preds))
    print(f"LinearRegression CV MAE = {np.mean(lr_maes):.4f} ± {np.std(lr_maes):.4f}, R2 = {np.mean(lr_r2s):.4f}")

    # Scale features (fit on full dataset before CV to keep consistent scaling across folds)
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    print("Using device:", device)

    # Cross-validation training loop for the PyTorch MLP
    results = []
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold = 0
    for train_idx, val_idx in kf.split(X):
        fold += 1
        print("="*40)
        print(f"FOLD {fold}/{args.folds}   (train {len(train_idx)}  val {len(val_idx)})")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Convert to tensors and loaders
        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

        model = MLP(input_dim=n_features, hidden_sizes=tuple(args.hidden_sizes), dropout=args.dropout).to(device)
        loss_fn = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=args.lr_patience)



        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        for epoch in range(1, args.epochs+1):
            train_loss = train_one_epoch(model, optimizer, loss_fn, train_loader, device)
            _, _, val_scores = evaluate(model, loss_fn, val_loader, device)
            val_loss = val_scores["mse"]
            scheduler.step(val_loss)
            if val_loss < best_val_loss - 1e-12:
                best_val_loss = val_loss
                best_model_state = deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch % args.print_every == 0 or epoch == 1:
                print(f"Epoch {epoch:04d}  train_mse={train_loss:.6f}  val_mse={val_loss:.6f}  best_val_mse={best_val_loss:.6f}  patience={patience_counter}")

            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch} (patience {args.patience})")
                break

        # load best model state
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # evaluate on validation set and record metrics
        preds, truths, metrics = evaluate(model, loss_fn, val_loader, device)
        print(f"Fold {fold} results: MSE={metrics['mse']:.6f}  MAE={metrics['mae']:.6f}  R2={metrics['r2']:.6f}")

        # save model for this fold
        model_path = f"best_model_fold{fold}.pt"
        torch.save(model.state_dict(), model_path)
        print("Saved model ->", model_path)

        results.append({"fold": fold, "mse": metrics['mse'], "mae": metrics['mae'], "r2": metrics['r2']})

    # aggregate CV results
    df_res = pd.DataFrame(results)
    print("="*40)
    print("Cross-validation summary:")
    print(df_res.describe().loc[['mean','std']])

    # Save CV results
    df_res.to_csv("cv_results.csv", index=False)
    print("Saved cv_results.csv")

    # Train final model on full data (with a small val split for early stopping)
    print("Training final model on full dataset (with 10% val split for early stopping)")
    X_tr, X_val_full, y_tr, y_val_full = train_test_split(X, y, test_size=0.1, random_state=args.seed, shuffle=True)
    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    val_ds = TensorDataset(torch.from_numpy(X_val_full), torch.from_numpy(y_val_full))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    final_model = MLP(input_dim=n_features, hidden_sizes=tuple(args.hidden_sizes), dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(final_model.parameters(), lr=args.lr, weight_decay=args.l2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=args.lr_patience, )

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(1, args.epochs+1):
        train_loss = train_one_epoch(final_model, optimizer, loss_fn, train_loader, device)
        _, _, val_scores = evaluate(final_model, loss_fn, val_loader, device)
        val_loss = val_scores["mse"]
        scheduler.step(val_loss)
        if val_loss < best_val_loss - 1e-12:
            best_val_loss = val_loss
            best_state = deepcopy(final_model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % args.print_every == 0 or epoch == 1:
            print(f"[FINAL] Epoch {epoch:04d}  train_mse={train_loss:.6f}  val_mse={val_loss:.6f}  best_val_mse={best_val_loss:.6f}  patience={patience_counter}")

        if patience_counter >= args.patience:
            print(f"[FINAL] Early stopping at epoch {epoch} (patience {args.patience})")
            break

    if best_state is not None:
        final_model.load_state_dict(best_state)

    # evaluate final_model on held-out validation and whole dataset
    preds_val, truths_val, val_metrics = evaluate(final_model, loss_fn, val_loader, device)
    preds_all, truths_all, all_metrics = evaluate(final_model, loss_fn, DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), batch_size=args.batch_size), device)
    print("[FINAL] Val metrics:", val_metrics)
    print("[FINAL] All-data metrics:", all_metrics)

    torch.save(final_model.state_dict(), "final_model.pt")
    print("Saved final model -> final_model.pt")

    # Save scaler for later inference
    import joblib
    joblib.dump(scaler, "scaler.gz")
    print("Saved scaler -> scaler.gz")

    # Save summary CSV
    summary = {
        "baseline_mean_mae": baseline_mae,
        "linearreg_cv_mae_mean": np.mean(lr_maes),
        "linearreg_cv_mae_std": np.std(lr_maes),
        "mlp_cv_mae_mean": df_res["mae"].mean(),
        "mlp_cv_mae_std": df_res["mae"].std(),
        "final_val_mae": val_metrics["mae"],
        "final_val_mse": val_metrics["mse"],
        "final_val_r2": val_metrics["r2"],
    }
    pd.DataFrame([summary]).to_csv("training_summary.csv", index=False)
    print("Saved training_summary.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a regularized MLP regression on compositions")
    parser.add_argument("--csv", type=str, default="template_compositions_noindex.csv", help="path to template CSV")
    parser.add_argument("--target", type=str, default=None, help="target column name (optional)")
    parser.add_argument("--folds", type=int, default=5, help="k for KFold CV")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--epochs", type=int, default=1000, help="max epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--l2", type=float, default=1e-4, help="L2 weight decay")
    parser.add_argument("--dropout", type=float, default=0.3, help="dropout rate")
    parser.add_argument("--hidden_sizes", type=int, nargs="+", default=[32,16,8], help="hidden layer sizes")
    parser.add_argument("--patience", type=int, default=50, help="early stopping patience (epochs)")
    parser.add_argument("--lr_patience", type=int, default=10, help="ReduceLROnPlateau patience")
    parser.add_argument("--print_every", type=int, default=10, help="print progress every N epochs")
    parser.add_argument("--force_cpu", action="store_true", help="force CPU even if CUDA available")
    args = parser.parse_args()
    main(args)

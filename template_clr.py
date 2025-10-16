"""
Material Properties Prediction from Element Fractions (fixed + improved)
===========================================================================
- Robust parser (implicit coeff = 1.0)
- Correct engineered features (mixing entropy, delta radius in percent)
- Attention MLP fix (embed dim divisible by n_heads)
- RandomForest baseline (KFold CV) + NN training with validation
- Ensemble (RF + best NN) and comparative metrics
Author: AI Assistant
Date: 2025
"""
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)
DEBUG = False
ELEMENT_PROPERTIES = {
    'Al': {'atomic_number': 13, 'atomic_mass': 26.98, 'electronegativity': 1.61,
           'atomic_radius': 143, 'melting_point': 933.5, 'density': 2.70},
    'C': {'atomic_number': 6, 'atomic_mass': 12.01, 'electronegativity': 2.55,
          'atomic_radius': 77, 'melting_point': 3823, 'density': 2.26},
    'Co': {'atomic_number': 27, 'atomic_mass': 58.93, 'electronegativity': 1.88,
           'atomic_radius': 125, 'melting_point': 1768, 'density': 8.90},
    'Cr': {'atomic_number': 24, 'atomic_mass': 52.00, 'electronegativity': 1.66,
           'atomic_radius': 128, 'melting_point': 2180, 'density': 7.19},
    'Hf': {'atomic_number': 72, 'atomic_mass': 178.49, 'electronegativity': 1.30,
           'atomic_radius': 159, 'melting_point': 2506, 'density': 13.31},
    'Mo': {'atomic_number': 42, 'atomic_mass': 95.95, 'electronegativity': 2.16,
           'atomic_radius': 139, 'melting_point': 2896, 'density': 10.28},
    'Nb': {'atomic_number': 41, 'atomic_mass': 92.91, 'electronegativity': 1.60,
           'atomic_radius': 146, 'melting_point': 2750, 'density': 8.57},
    'Si': {'atomic_number': 14, 'atomic_mass': 28.09, 'electronegativity': 1.90,
           'atomic_radius': 118, 'melting_point': 1687, 'density': 2.33},
    'Ta': {'atomic_number': 73, 'atomic_mass': 180.95, 'electronegativity': 1.50,
           'atomic_radius': 146, 'melting_point': 3290, 'density': 16.65},
    'Ti': {'atomic_number': 22, 'atomic_mass': 47.87, 'electronegativity': 1.54,
           'atomic_radius': 147, 'melting_point': 1941, 'density': 4.51},
    'V': {'atomic_number': 23, 'atomic_mass': 50.94, 'electronegativity': 1.63,
          'atomic_radius': 134, 'melting_point': 2183, 'density': 6.11},
    'W': {'atomic_number': 74, 'atomic_mass': 183.84, 'electronegativity': 2.36,
          'atomic_radius': 139, 'melting_point': 3695, 'density': 19.25},
    'Zr': {'atomic_number': 40, 'atomic_mass': 91.22, 'electronegativity': 1.33,
           'atomic_radius': 160, 'melting_point': 2128, 'density': 6.51}
}
def metrics_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else float('nan')
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.any() else float('nan')
    return {'RMSE': float(rmse), 'MAE': float(mae), 'R2': float(r2), 'MAPE': float(mape)}
def calculate_mixture_properties(composition_vector: np.ndarray,
                                 element_list: List[str]) -> Dict[str, float]:
    """
    Weighted averages + mixing entropy + atomic radius mismatch (delta) in percent.
    composition_vector may be mole fractions (sums ~1).
    """
    props = {}
    prop_names = ['atomic_number', 'atomic_mass', 'electronegativity',
                  'atomic_radius', 'melting_point', 'density']

    total = float(np.sum(composition_vector))
    if total <= 0:
        for pn in prop_names:
            props[f'avg_{pn}'] = 0.0
        props['mixing_entropy'] = 0.0
        props['delta_atomic_radius'] = 0.0
        return props

    frac = composition_vector / total
    for pn in prop_names:
        s = 0.0
        for i, el in enumerate(element_list):
            if el in ELEMENT_PROPERTIES and frac[i] > 0:
                s += frac[i] * ELEMENT_PROPERTIES[el][pn]
        props[f'avg_{pn}'] = float(s)
    s_entropy = 0.0
    for f in frac:
        if f > 0:
            s_entropy -= float(f) * float(np.log(f))
    props['mixing_entropy'] = float(s_entropy)
    avg_r = props['avg_atomic_radius']
    if avg_r == 0:
        props['delta_atomic_radius'] = 0.0
    else:
        delta_sum = 0.0
        for i, el in enumerate(element_list):
            if el in ELEMENT_PROPERTIES and frac[i] > 0:
                r_i = ELEMENT_PROPERTIES[el]['atomic_radius']
                delta_sum += frac[i] * ((1 - (r_i / avg_r)) ** 2)
        props['delta_atomic_radius'] = float(np.sqrt(delta_sum) * 100.0)

    return props
def load_and_preprocess_data(csv_path: str,
                             target_cols: List[str] = ['CTvMPa', 'YoungsModulus'],
                             test_size: float = 0.2,
                             add_engineered_features: bool = True) -> Tuple:
    """
    Returns:
      X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled,
      X_train_raw, X_test_raw, y_train_raw, y_test_raw,
      element_list, scaler_X, scaler_y, feature_names, target_names
    """
    print(f"\nLoading data from {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    available_targets = [t for t in target_cols if t in df.columns]
    if len(available_targets) == 0:
        raise ValueError(f"No requested target columns present in CSV. Asked {target_cols}")
    if len(available_targets) < len(target_cols):
        print(f"Warning: only found targets: {available_targets}")
    element_columns = [col for col in df.columns if col not in available_targets]
    print(f"\nDetected element columns: {element_columns}")

    X_comp = df[element_columns].values.astype(float)
    feature_names = element_columns.copy()

    if add_engineered_features:
        print("Calculating engineered features...")
        eng_list = []
        for i in range(len(X_comp)):
            eng_list.append(list(calculate_mixture_properties(X_comp[i], element_columns).values()))
        X_eng = np.array(eng_list, dtype=float)
        X_full = np.hstack([X_comp, X_eng])
        engineered_names = list(calculate_mixture_properties(X_comp[0], element_columns).keys())
        feature_names.extend(engineered_names)
        print(f"Added engineered features: {engineered_names}")
    else:
        X_full = X_comp

    y = df[available_targets].values.astype(float)
    valid_idx = ~np.isnan(y).any(axis=1)
    removed = (~valid_idx).sum()
    if removed > 0:
        print(f"Removed {removed} rows with NaN targets")
    X_full = X_full[valid_idx]
    X_comp = X_comp[valid_idx]
    y = y[valid_idx]
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_full, y, test_size=test_size, random_state=42, shuffle=True
    )
    print(f"Train samples: {X_train_raw.shape[0]}, Test samples: {X_test_raw.shape[0]}")
    scaler_X = RobustScaler()
    X_train_scaled = scaler_X.fit_transform(X_train_raw)
    X_test_scaled = scaler_X.transform(X_test_raw)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train_raw)
    y_test_scaled = scaler_y.transform(y_test_raw)

    return (X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled,
            X_train_raw, X_test_raw, y_train_raw, y_test_raw,
            element_columns, scaler_X, scaler_y, feature_names, available_targets)

class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(x + self.net(x))

class EnhancedMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int=1, dropout: float=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        layers.append(nn.Linear(prev, hidden_dims[0])); layers.append(nn.BatchNorm1d(hidden_dims[0])); layers.append(nn.ReLU()); layers.append(nn.Dropout(dropout))
        for i in range(len(hidden_dims)-1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1])); layers.append(nn.BatchNorm1d(hidden_dims[i+1])); layers.append(nn.ReLU()); layers.append(nn.Dropout(dropout))
        self.fe = nn.Sequential(*layers)
        self.out = nn.Linear(hidden_dims[-1], output_dim)
    def forward(self, x):
        f = self.fe(x)
        return self.out(f)

class AttentionMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int=1, dropout: float=0.3, n_heads: int=3):
        super().__init__()
        embed_dim = input_dim
        if embed_dim % n_heads != 0:
            embed_dim = input_dim + (n_heads - (input_dim % n_heads))
        self.in_proj = nn.Linear(input_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.proj_out = nn.Linear(embed_dim, embed_dim)
        layers = []
        prev = embed_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h)); layers.append(nn.BatchNorm1d(h)); layers.append(nn.ReLU()); layers.append(nn.Dropout(dropout))
            prev = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(prev, output_dim)
    def forward(self, x):
        x_proj = self.in_proj(x)
        x_seq = x_proj.unsqueeze(1)
        att_out, _ = self.attn(x_seq, x_seq, x_seq)
        att = att_out.squeeze(1)
        comb = x_proj + self.proj_out(att)
        h = self.mlp(comb)
        return self.out(h)

class DeepResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int=256, n_blocks: int=3, output_dim: int=1, dropout: float=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.out = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        x = self.inp(x)
        for b in self.blocks:
            x = b(x)
        return self.out(x)

class EnsembleModel(nn.Module):
    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.weights = nn.Parameter(torch.ones(len(models))/len(models))
    def forward(self, x):
        outs = torch.stack([m(x) for m in self.models])
        w = torch.softmax(self.weights, dim=0)
        return torch.sum(outs * w.view(-1,1,1), dim=0)
def train_nn_model(model: nn.Module, X_train, y_train, X_val, y_val,
                   epochs:int=200, lr:float=1e-3, weight_decay:float=1e-5, batch_size:int=32, device:str='cpu', patience:int=30):
    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=10, verbose=False)

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    best_state = None
    best_val = float('inf')
    patience_ctr = 0
    history = {'train_loss':[], 'val_loss':[]}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= max(1, len(train_loader))
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item()
        val_loss /= max(1, len(val_loader))
        scheduler.step(val_loss)

        history['train_loss'].append(train_loss); history['val_loss'].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        if (epoch+1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs} - train {train_loss:.6f}, val {val_loss:.6f}")

        if patience_ctr >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history

def evaluate_nn_on_test(model: nn.Module, X_test_scaled, y_test_scaled, scaler_y, target_names, device='cpu'):
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        X_t = torch.FloatTensor(X_test_scaled).to(device)
        preds_scaled = model(X_t).cpu().numpy()
    preds = scaler_y.inverse_transform(preds_scaled)
    actuals = scaler_y.inverse_transform(y_test_scaled)
    per_target = {}
    for i, t in enumerate(target_names):
        per_target[t] = metrics_regression(actuals[:,i], preds[:,i])
    return per_target, preds, actuals
def rf_kfold_cv(X_raw: np.ndarray, y_raw: np.ndarray, target_index:int=0, n_splits:int=5):
    """
    Returns trained RF on the full training set and CV metrics for the selected target.
    """
    y_single = y_raw[:, target_index]
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    rmses = []; r2s = []
    for train_idx, val_idx in kf.split(X_raw):
        Xtr, Xval = X_raw[train_idx], X_raw[val_idx]
        ytr, yval = y_single[train_idx], y_single[val_idx]
        rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
        rf.fit(Xtr, ytr)
        pred = rf.predict(Xval)
        rmses.append(np.sqrt(mean_squared_error(yval, pred)))
        r2s.append(r2_score(yval, pred))
    print(f"[RF CV] target idx {target_index} -> RMSE: {np.mean(rmses):.4f} ± {np.std(rmses):.4f}, R2: {np.mean(r2s):.4f}")
    rf_final = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    rf_final.fit(X_raw, y_single)
    return rf_final
def normalize_element_token(el_token: str) -> str:
    """
    Convert user token to proper element capitalization (e.g. 'al' -> 'Al', 'co' -> 'Co').
    This uses a simple title-case mapping that works for 1-2 letter element symbols.
    """
    t = el_token.strip()
    if len(t) == 0:
        return t
    if len(t) == 1:
        return t.upper()
    return t[0].upper() + t[1:].lower()

def parse_composition_input(user_input: str) -> Dict[str, float]:
    """
    Parse strings like:
      - "Al=0.2, Ti=0.3"
      - "Al0.2Ti0.3V"
      - "Al 0.2 Ta Ti V"
    Elements without explicit numbers get 1.0
    Returns {ElementSymbol: value (not normalized)}
    """
    comp = {}
    s = user_input.strip()
    parts = [p.strip() for p in re.split('[,;]+', s) if p.strip()]
    for part in parts:
        if '=' in part:
            el, val = part.split('=',1)
            el = normalize_element_token(el)
            try:
                comp[el] = comp.get(el, 0.0) + float(val.strip())
            except Exception as e:
                raise ValueError(f"Couldn't parse numeric value in segment '{part}'")
            continue
        matches = re.findall(r'([A-Za-z]{1,2})([0-9]*\.?[0-9]*)', part)
        if matches:
            for el_raw, num in matches:
                el = normalize_element_token(el_raw)
                if num is None or num == '':
                    val = 1.0
                else:
                    val = float(num)
                comp[el] = comp.get(el, 0.0) + val
            continue
        tokens = part.split()
        if len(tokens) == 2 and re.match(r'^[A-Za-z]{1,2}$', tokens[0]):
            el = normalize_element_token(tokens[0])
            comp[el] = comp.get(el,0.0) + float(tokens[1])
            continue
        t = part.strip()
        if re.match(r'^[A-Za-z]{1,2}$', t):
            el = normalize_element_token(t)
            comp[el] = comp.get(el,0.0) + 1.0
            continue
        raise ValueError(f"Could not parse composition segment '{part}'")
    return comp

def assemble_raw_feature_row(composition_dict: Dict[str,float], element_list: List[str], feature_names: List[str]) -> np.ndarray:
    """
    Build raw feature row (composition vector aligned with element_list + engineered features in same order).
    composition_dict is not normalized (we will normalize here).
    """
    total = sum(composition_dict.values())
    if total == 0:
        raise ValueError("Composition sum to zero")
    comp_norm = {k: v/total for k,v in composition_dict.items()}
    comp_vector = np.zeros(len(element_list), dtype=float)
    for i, el in enumerate(element_list):
        if el in comp_norm:
            comp_vector[i] = comp_norm[el]
    atomic_props = calculate_mixture_properties(comp_vector, element_list)
    if len(feature_names) > len(element_list):
        engineered_vals = list(atomic_props.values())
        row = np.concatenate([comp_vector, engineered_vals]).reshape(1,-1)
    else:
        row = comp_vector.reshape(1,-1)
    return row, comp_norm, atomic_props
def main():
    CSV_PATH = 'template_clr.csv'
    TARGET_COLS = ['CTvMPa', 'YoungsModulus']
    HIDDEN_DIMS = [256,128,64,32]
    EPOCHS = 250
    BATCH_SIZE = 16
    LR = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    RF_CV_FOLDS = 5

    print("="*80)
    print("Material Predictor - training run")
    print("="*80)
    print(f"Device: {DEVICE}")

    (X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled,
     X_train_raw, X_test_raw, y_train_raw, y_test_raw,
     element_list, scaler_X, scaler_y, feature_names, target_names) = load_and_preprocess_data(
        CSV_PATH, target_cols=TARGET_COLS, test_size=0.2, add_engineered_features=True
    )

    print(f"\nElement list (order matters): {element_list}")
    print(f"Feature names length: {len(feature_names)}")
    print(f"Targets: {target_names}")
    print("\nTraining RandomForest baseline with CV (on raw features)...")
    rf = rf_kfold_cv(X_train_raw, y_train_raw, target_index=0, n_splits=RF_CV_FOLDS)
    rf_preds_test = rf.predict(X_test_raw)
    rf_metrics = metrics_regression(y_test_raw[:,0], rf_preds_test)
    print(f"[RF test] CTvMPa -> RMSE: {rf_metrics['RMSE']:.4f}, MAE: {rf_metrics['MAE']:.4f}, R2: {rf_metrics['R2']:.4f}")
    X_tr_full = X_train_scaled.copy()
    y_tr_full = y_train_scaled.copy()
    X_tr, X_val, y_tr, y_val = train_test_split(X_tr_full, y_tr_full, test_size=0.2, random_state=42, shuffle=True)
    models = {
        'EnhancedMLP': EnhancedMLP(X_train_scaled.shape[1], HIDDEN_DIMS, output_dim=y_train_scaled.shape[1], dropout=0.3),
        'AttentionMLP': AttentionMLP(X_train_scaled.shape[1], HIDDEN_DIMS, output_dim=y_train_scaled.shape[1], dropout=0.3, n_heads=3),
        'DeepResidual': DeepResidualMLP(X_train_scaled.shape[1], hidden_dim=256, n_blocks=4, output_dim=y_train_scaled.shape[1], dropout=0.3)
    }

    results = {}
    for name, model in models.items():
        print("\n" + "="*60)
        print(f"Training NN: {name}")
        print("="*60)
        model_trained, history = train_nn_model(model, X_tr, y_tr, X_val, y_val,
                                                epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, device=DEVICE, patience=30)
        per_target, preds_scaled, actuals_scaled = evaluate_nn_on_test(model_trained, X_test_scaled, y_test_scaled, scaler_y, target_names, device=DEVICE)
        print(f"\n{name} Test metrics:")
        for t in target_names:
            m = per_target[t]
            print(f"  {t} -> RMSE: {m['RMSE']:.4f}, MAE: {m['MAE']:.4f}, R2: {m['R2']:.4f}, MAPE: {m['MAPE']:.2f}%")
        agg_rmse = np.mean([per_target[t]['RMSE'] for t in target_names])
        results[name] = {'model': model_trained, 'metrics': per_target, 'agg_RMSE': agg_rmse}
    best_nn_name = min(results.keys(), key=lambda k: results[k]['agg_RMSE'])
    best_nn = results[best_nn_name]['model']
    print("\n" + "="*80)
    print(f"Best NN model by aggregate RMSE: {best_nn_name}")
    print("="*80)
    rf_preds = rf_preds_test.reshape(-1,1) if len(target_names)==1 else None
    best_nn.eval()
    with torch.no_grad():
        nn_preds_scaled = best_nn(torch.FloatTensor(X_test_scaled).to(DEVICE)).cpu().numpy()
    nn_preds = scaler_y.inverse_transform(nn_preds_scaled)
    actuals = scaler_y.inverse_transform(y_test_scaled)
    print("\nBest NN (test) metrics:")
    nn_per_target = {}
    for i,t in enumerate(target_names):
        nn_per_target[t] = metrics_regression(actuals[:,i], nn_preds[:,i])
        print(f"  {t} -> RMSE: {nn_per_target[t]['RMSE']:.4f}, MAE: {nn_per_target[t]['MAE']:.4f}, R2: {nn_per_target[t]['R2']:.4f}")
    print("\nRandomForest vs NN comparison (CTvMPa target index 0):")
    rf_metrics_full = metrics_regression(actuals[:,0], rf_preds_test)
    nn_metrics_ct = metrics_regression(actuals[:,0], nn_preds[:,0])
    print(f"  RF CTvMPa -> RMSE: {rf_metrics_full['RMSE']:.4f}, R2: {rf_metrics_full['R2']:.4f}")
    print(f"  BestNN CTvMPa -> RMSE: {nn_metrics_ct['RMSE']:.4f}, R2: {nn_metrics_ct['R2']:.4f}")
    ensemble_preds = nn_preds.copy()
    if rf_preds_test is not None:
        ensemble_preds[:,0] = 0.5 * (rf_preds_test.flatten() + nn_preds[:,0])
        ens_metrics_ct = metrics_regression(actuals[:,0], ensemble_preds[:,0])
        print(f"\nEnsemble (RF + NN) CTvMPa -> RMSE: {ens_metrics_ct['RMSE']:.4f}, R2: {ens_metrics_ct['R2']:.4f}")
    print("\n" + "="*80)
    print("FINAL EVALUATION SUMMARY (on test set)")
    print("="*80)
    print(f"Targets: {target_names}")
    print(f"\nRandomForest (CTvMPa only): RMSE={rf_metrics_full['RMSE']:.4f}, R2={rf_metrics_full['R2']:.4f}")
    print(f"Best NN ({best_nn_name}):")
    for t in target_names:
        m = nn_per_target[t]
        print(f"  {t}: RMSE={m['RMSE']:.4f}, MAE={m['MAE']:.4f}, R2={m['R2']:.4f}, MAPE={m['MAPE']:.2f}%")
    if rf_preds_test is not None:
        print(f"Ensemble (RF + BestNN) on CTvMPa: RMSE={ens_metrics_ct['RMSE']:.4f}, R2={ens_metrics_ct['R2']:.4f}")
    torch.save({
        'model_state_dict': best_nn.state_dict(),
        'model_name': best_nn_name,
        'element_list': element_list,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'feature_names': feature_names,
        'target_names': target_names
    }, 'best_model_multi_target_best_nn.pth')
    print("\nSaved best NN to 'best_model_multi_target_best_nn.pth'")
    try:
        import joblib
        joblib.dump(rf, 'rf_ctvmpa_baseline.pkl')
        print("Saved RF as 'rf_ctvmpa_baseline.pkl'")
    except Exception:
        pass
    print("\nInteractive prediction — enter compositions like 'Al0.2TaTiV' or 'Al=0.2,Ti=0.3' (type 'quit' to exit)")
    while True:
        ui = input("Enter composition: ").strip()
        if ui.lower() in ['quit','exit','q']:
            break
        try:
            comp = parse_composition_input(ui)
            X_row_raw, comp_norm, atomic_props = assemble_raw_feature_row(comp, element_list, feature_names)
            rf_pred = rf.predict(X_row_raw)[0]
            X_row_scaled = scaler_X.transform(X_row_raw)
            with torch.no_grad():
                ypred_scaled = best_nn(torch.FloatTensor(X_row_scaled).to(DEVICE)).cpu().numpy()
            ypred = scaler_y.inverse_transform(ypred_scaled)[0]
            ensemble_first = 0.5 * (rf_pred + float(ypred[0]))

            print("\n" + "-"*60)
            print("Predictions:")
            print(f"  RF (CTvMPa - baseline): {rf_pred:.4f}")
            for i,tname in enumerate(target_names):
                print(f"  NN ({best_nn_name}) {tname}: {float(ypred[i]):.4f}")
            print(f"  Ensemble (RF + NN) CTvMPa: {ensemble_first:.4f}")

            print("\nNormalized composition (atomic fractions):")
            for k,v in comp_norm.items():
                print(f"  {k}: {v:.4f}")
            print("\nCalculated atomic properties (engineered):")
            for k,v in atomic_props.items():
                print(f"  {k}: {v:.6f}")
            print("-"*60 + "\n")
        except Exception as e:
            print("Error:", e)

if __name__ == "__main__":
    main()

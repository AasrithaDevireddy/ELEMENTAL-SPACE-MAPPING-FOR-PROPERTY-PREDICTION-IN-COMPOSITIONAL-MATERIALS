import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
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
def calculate_mixture_properties(composition_vector: np.ndarray,
                                 element_list: List[str]) -> Dict[str, float]:
    """
    Calculate weighted average atomic properties from composition.
    composition_vector may be mole fractions (should sum to ~1). Returns:
      avg_atomic_number, avg_atomic_mass, avg_electronegativity,
      avg_atomic_radius, avg_melting_point, avg_density,
      mixing_entropy (unitless), delta_atomic_radius (percent)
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
    Load element-based CSV data and preprocess for neural network training.
    Returns:
      X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled,
      X_train_raw, X_test_raw, y_train_raw, y_test_raw,
      element_list, scaler_X, scaler_y, feature_names, target_names
    """
    print(f"\nLoading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    available_targets = [t for t in target_cols if t in df.columns]
    if len(available_targets) == 0:
        raise ValueError(f"No requested target columns present in CSV. Asked for {target_cols}, found none.")
    if len(available_targets) < len(target_cols):
        print(f"Warning: Not all requested targets found. Will use: {available_targets}")
    element_columns = [col for col in df.columns if col not in available_targets]
    print(f"\nElement columns: {element_columns}")

    X_composition = df[element_columns].values.astype(float)
    print(f"Composition matrix shape: {X_composition.shape}")

    feature_names = element_columns.copy()
    engineered_names = []
    if add_engineered_features:
        print("\nCalculating engineered atomic property features...")
        engineered_features = []
        for i in range(len(df)):
            props = calculate_mixture_properties(X_composition[i], element_columns)
            engineered_features.append(list(props.values()))
        X_engineered = np.array(engineered_features, dtype=float)
        X_full = np.hstack([X_composition, X_engineered])
        engineered_names = list(calculate_mixture_properties(X_composition[0], element_columns).keys())
        feature_names.extend(engineered_names)
        print(f"Added {len(engineered_names)} engineered features: {engineered_names}")
    else:
        X_full = X_composition

    print(f"Final feature matrix shape: {X_full.shape}")
    y = df[available_targets].values.astype(float)
    print(f"Target matrix shape: {y.shape}")
    print(f"Target columns: {available_targets}")
    for i, t in enumerate(available_targets):
        print(f"  {t}: [{np.nanmin(y[:, i]):.2f}, {np.nanmax(y[:, i]):.2f}]")
    valid_idx = ~np.isnan(y).any(axis=1)
    removed = (~valid_idx).sum()
    if removed > 0:
        print(f"Removed {removed} invalid samples with NaN targets")
    X_full = X_full[valid_idx]
    X_composition = X_composition[valid_idx]
    y = y[valid_idx]
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_full, y, test_size=test_size, random_state=42, shuffle=True
    )
    print(f"\nTrain set: {X_train_raw.shape[0]} samples")
    print(f"Test set: {X_test_raw.shape[0]} samples")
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
        super(ResidualBlock, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.network(x))


class EnhancedMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int],
                 output_dim: int = 1, dropout: float = 0.3):
        super(EnhancedMLP, self).__init__()
        layers = []
        prev_dim = input_dim
        layers.append(nn.Linear(prev_dim, hidden_dims[0]))
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.BatchNorm1d(hidden_dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        self.feature_extractor = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_dims[-1], output_dim)

    def forward(self, x):
        features = self.feature_extractor(x)
        return self.output_layer(features)


class AttentionMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int],
                 output_dim: int = 1, dropout: float = 0.3, n_heads: int = 3):
        super(AttentionMLP, self).__init__()
        embed_dim = input_dim
        if embed_dim % n_heads != 0:
            embed_dim = input_dim + (n_heads - (input_dim % n_heads))

        self.proj_in = nn.Linear(input_dim, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.proj_out = nn.Linear(embed_dim, embed_dim)

        layers = []
        prev_dim = embed_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_dim, output_dim)

    def forward(self, x):
        x_proj = self.proj_in(x)         
        x_att_in = x_proj.unsqueeze(1)    
        att_out, _ = self.attention(x_att_in, x_att_in, x_att_in)
        att_out = att_out.squeeze(1)
        x_comb = x_proj + self.proj_out(att_out)
        x = self.mlp(x_comb)
        return self.output_layer(x)


class DeepResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256,
                 n_blocks: int = 3, output_dim: int = 1, dropout: float = 0.3):
        super(DeepResidualMLP, self).__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        self.residual_blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.residual_blocks:
            x = block(x)
        return self.output_layer(x)


class EnsembleModel(nn.Module):
    def __init__(self, models: List[nn.Module]):
        super(EnsembleModel, self).__init__()
        self.models = nn.ModuleList(models)
        self.weights = nn.Parameter(torch.ones(len(models)) / len(models))

    def forward(self, x):
        outputs = torch.stack([model(x) for model in self.models])
        weights = torch.softmax(self.weights, dim=0)
        return torch.sum(outputs * weights.view(-1, 1, 1), dim=0)
def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader: DataLoader,
                epochs: int = 200,
                learning_rate: float = 0.001,
                weight_decay: float = 1e-5,
                patience: int = 30,
                device: str = 'cpu') -> Dict:
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=False)

    history = {'train_loss': [], 'val_loss': [], 'lr': []}
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= max(1, len(train_loader))
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        val_loss /= max(1, len(val_loader))

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['lr'].append(current_lr)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Train: {train_loss:.6f}, Val: {val_loss:.6f}, LR: {current_lr:.6f}")

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return history


def evaluate_model(model: nn.Module,
                   test_loader: DataLoader,
                   scaler_y: StandardScaler,
                   target_names: List[str],
                   device: str = 'cpu') -> Dict:
    model = model.to(device)
    model.eval()
    all_preds = []
    all_actuals = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            all_preds.append(outputs.cpu().numpy())
            all_actuals.append(y_batch.numpy())

    preds_scaled = np.vstack(all_preds)
    actuals_scaled = np.vstack(all_actuals)

    preds = scaler_y.inverse_transform(preds_scaled)
    actuals = scaler_y.inverse_transform(actuals_scaled)

    per_target = {}
    rmse_list = []
    for i, name in enumerate(target_names):
        p = preds[:, i]
        a = actuals[:, i]
        mse = np.mean((p - a) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(p - a))
        r2 = r2_score(a, p)
        mask = a != 0
        mape = np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100 if mask.any() else np.nan
        per_target[name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'MAPE': mape}
        rmse_list.append(rmse)

    agg_rmse = float(np.mean(rmse_list)) if rmse_list else float('nan')

    return {'per_target': per_target, 'agg_RMSE': agg_rmse, 'predictions': preds, 'actuals': actuals}
def parse_composition_input(user_input: str) -> Dict[str, float]:
    """
    Robust parser:
      - Accepts "Al=0.2, Ti=0.3", "Al0.2Ti0.3", "Al 0.2, Ti", "Al0.2TaTiV"
      - Elements without numeric coefficients are assigned 1.0 (e.g. Ta -> 1.0)
    Returns dict {element: value} (not normalized).
    """
    comp: Dict[str, float] = {}
    s = user_input.strip()
    parts = [p.strip() for p in re.split('[,;]+', s) if p.strip()]

    for part in parts:
        if '=' in part:
            el, val = part.split('=', 1)
            el = el.strip()
            try:
                comp[el] = float(val.strip())
            except:
                raise ValueError(f"Couldn't parse number in '{part}'")
            continue
        matches = re.findall(r'([A-Z][a-z]?)([0-9]*\.?[0-9]*)', part)
        if matches:
            for el, num in matches:
                if el == '':
                    continue
                if num == '' or num is None:
                    val = 1.0
                else:
                    val = float(num)
                comp[el] = comp.get(el, 0.0) + val
            continue
        tokens = part.split()
        if len(tokens) == 2 and re.match(r'^[A-Za-z]{1,2}$', tokens[0]):
            el = tokens[0]
            comp[el] = float(tokens[1])
            continue
        t = part.strip()
        if re.match(r'^[A-Z][a-z]?$' , t):
            comp[t] = comp.get(t, 0.0) + 1.0
            continue

        raise ValueError(f"Could not parse composition segment '{part}'")

    return comp


def predict_properties(composition_dict: Dict[str, float],
                       model: nn.Module,
                       element_list: List[str],
                       scaler_X: RobustScaler,
                       scaler_y: StandardScaler,
                       feature_names: List[str],
                       target_names: List[str],
                       device: str = 'cpu') -> Dict:
    """
    Predict properties from composition. Returns predicted dict, normalized composition and atomic properties.
    """
    total = sum(composition_dict.values())
    if total == 0:
        raise ValueError("Composition fractions sum to zero")
    comp_norm = {k: v / total for k, v in composition_dict.items()}
    comp_vector = np.zeros(len(element_list), dtype=float)
    for i, element in enumerate(element_list):
        if element in comp_norm:
            comp_vector[i] = comp_norm[element]

    atomic_props = calculate_mixture_properties(comp_vector, element_list)
    if len(feature_names) > len(element_list):
        engineered_values = list(atomic_props.values())
        X = np.concatenate([comp_vector, engineered_values]).reshape(1, -1)
    else:
        X = comp_vector.reshape(1, -1)

    if DEBUG:
        print("\n[DEBUG] element_list order:", element_list)
        print("[DEBUG] comp_vector (aligned to element_list):", np.round(comp_vector, 6))
        print("[DEBUG] engineered feature names:", list(atomic_props.keys()))
        print("[DEBUG] engineered values:", np.round(list(atomic_props.values()), 6))
        print("[DEBUG] full X shape:", X.shape)

    X_scaled = scaler_X.transform(X)
    X_tensor = torch.FloatTensor(X_scaled).to(device)

    model = model.to(device)
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_tensor).cpu().numpy()
    y_pred = scaler_y.inverse_transform(y_pred_scaled)[0]

    predicted = {target_names[i]: float(y_pred[i]) for i in range(len(target_names))}
    return {
        'predicted': predicted,
        'normalized_composition': comp_norm,
        'atomic_properties': atomic_props
    }
def train_random_forest_baseline(X_train_raw: np.ndarray, y_train_raw: np.ndarray,
                                 X_val_raw: Optional[np.ndarray] = None, y_val_raw: Optional[np.ndarray] = None,
                                 target_index: int = 0, n_splits: int = 5) -> RandomForestRegressor:
    """
    Train a RandomForest on raw features/targets for a specified target_index (e.g., CTvMPa).
    Returns the fitted RandomForestRegressor trained on the full training set.
    """
    y_train_single = y_train_raw[:, target_index]
    rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train_raw, y_train_single)
    if X_val_raw is not None and y_val_raw is not None:
        y_val_single = y_val_raw[:, target_index]
        pred_val = rf.predict(X_val_raw)
        rmse = np.sqrt(mean_squared_error(y_val_single, pred_val))
        r2 = r2_score(y_val_single, pred_val)
        print(f"[RF baseline] CTvMPa on validation -> RMSE: {rmse:.4f}, R2: {r2:.4f}")

    return rf
def main():
    print("=" * 80)
    print("Advanced Material Properties Prediction (fixed)")
    print("=" * 80)
    CSV_PATH = 'template_compositions_noindex.csv'
    TARGET_COLS = ['CTvMPa', 'YoungsModulus']
    HIDDEN_DIMS = [256, 128, 64, 32]
    EPOCHS = 250
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-3
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\nDevice: {DEVICE}")

    (X_train, X_test, y_train, y_test,
     X_train_raw, X_test_raw, y_train_raw, y_test_raw,
     element_list, scaler_X, scaler_y, feature_names, target_names) = load_and_preprocess_data(
        CSV_PATH, target_cols=TARGET_COLS, add_engineered_features=True
    )

    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]

    print(f"\nInput dim: {input_dim}, Output dim: {output_dim}")
    print(f"Available elements (order matters): {element_list}")
    print(f"Feature names length: {len(feature_names)}")
    print("\nTraining RandomForest baseline (for CTvMPa)...")
    rf = train_random_forest_baseline(X_train_raw, y_train_raw, X_test_raw, y_test_raw, target_index=0)
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    models_config = {
        'Enhanced MLP': EnhancedMLP(input_dim, HIDDEN_DIMS, output_dim=output_dim, dropout=0.3),
        'Attention MLP': AttentionMLP(input_dim, HIDDEN_DIMS, output_dim=output_dim, dropout=0.3, n_heads=3),
        'Deep Residual': DeepResidualMLP(input_dim, hidden_dim=256, n_blocks=4, output_dim=output_dim, dropout=0.3)
    }

    results = {}

    for name, model in models_config.items():
        print(f"\n{'=' * 60}")
        print(f"Training: {name}")
        print(f"{'=' * 60}")

        history = train_model(model, train_loader, test_loader,
                              epochs=EPOCHS, learning_rate=LEARNING_RATE,
                              device=DEVICE, patience=30)
        metrics = evaluate_model(model, test_loader, scaler_y, target_names, DEVICE)

        print(f"\n{name} Results (per target):")
        for tname, m in metrics['per_target'].items():
            print(f"  {tname} -> RMSE: {m['RMSE']:.4f}, MAE: {m['MAE']:.4f}, R²: {m['R2']:.4f}, MAPE: {m['MAPE']:.2f}%")
        print(f"  Aggregate RMSE (mean across targets): {metrics['agg_RMSE']:.4f}")

        results[name] = {'model': model, 'metrics': metrics}
    best_name = min(results.keys(), key=lambda k: results[k]['metrics']['agg_RMSE'])
    best_model = results[best_name]['model']
    print(f"\n{'=' * 80}")
    print(f"Best NN Model: {best_name}")
    print(f"{'=' * 80}")
    print("\n" + "=" * 60)
    print("PROPERTY PREDICTION (multi-target). Examples:")
    print("  - Al=0.2, Ti=0.3, V=0.5")
    print("  - Al0.2TaTiV  (elements without numbers -> treated as 1.0)")
    print("Type 'quit' to exit\n")

    while True:
        user_input = input("Enter composition: ").strip()
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        try:
            comp_dict = parse_composition_input(user_input)
            print("Parsed (raw) composition:", comp_dict)
            comp_vector = np.zeros(len(element_list), dtype=float)
            total = sum(comp_dict.values())
            if total == 0:
                print("Error: parsed composition sums to zero.")
                continue
            comp_norm = {k: v / total for k, v in comp_dict.items()}
            for i, el in enumerate(element_list):
                if el in comp_norm:
                    comp_vector[i] = comp_norm[el]

            atomic_props = calculate_mixture_properties(comp_vector, element_list)
            if len(feature_names) > len(element_list):
                engineered_values = list(atomic_props.values())
                X_raw_row = np.concatenate([comp_vector, engineered_values]).reshape(1, -1)
            else:
                X_raw_row = comp_vector.reshape(1, -1)
            rf_pred = rf.predict(X_raw_row)[0]
            print(f"\n[RF baseline] CTvMPa prediction: {rf_pred:.4f} (single-target)")
            result = predict_properties(comp_dict, best_model, element_list,
                                        scaler_X, scaler_y, feature_names, target_names, DEVICE)
            print(f"\n{'─'*60}")
            print("NN Predictions:")
            for tname, val in result['predicted'].items():
                print(f"  {tname}: {val:.4f}")
            print("\nNormalized Composition:")
            for el, frac in result['normalized_composition'].items():
                print(f"  {el}: {frac:.4f}")
            print("\nCalculated Atomic Properties:")
            for prop, val in result['atomic_properties'].items():
                print(f"  {prop}: {val:.6f}")
            print(f"{'─'*60}\n")

        except Exception as e:
            print(f"Error: {e}\n")
    torch.save({
        'model_state_dict': best_model.state_dict(),
        'model_name': best_name,
        'element_list': element_list,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'feature_names': feature_names,
        'target_names': target_names
    }, 'best_model_multi_target_fixed.pth')
    print("\nModel saved to 'best_model_multi_target_fixed.pth'")


if __name__ == "__main__":
    main()

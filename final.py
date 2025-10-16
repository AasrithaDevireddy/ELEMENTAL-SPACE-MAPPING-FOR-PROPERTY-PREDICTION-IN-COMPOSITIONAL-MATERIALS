import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)

class CompositionParser:
    """Parse chemical composition strings into numerical feature vectors."""
    
    def __init__(self):
        self.element_list = []
        self.element_to_idx = {}
        
    def parse_composition(self, composition_str: str) -> Dict[str, float]:
        """
        Parse a composition string like 'Al0.2TaTiV' into element fractions.
        
        Args:
            composition_str: String representation of composition
            
        Returns:
            Dictionary mapping element to fraction
        """
        pattern = r'([A-Z][a-z]?)(\d*\.?\d*)'
        matches = re.findall(pattern, composition_str)
        
        composition_dict = {}
        for element, fraction in matches:
            if fraction == '':
                fraction = 1.0
            else:
                fraction = float(fraction)
            composition_dict[element] = fraction
        total = sum(composition_dict.values())
        if total > 0:
            composition_dict = {k: v/total for k, v in composition_dict.items()}
            
        return composition_dict
    
    def fit(self, compositions: List[str]):
        """
        Build the element vocabulary from all compositions.
        
        Args:
            compositions: List of composition strings
        """
        elements_set = set()
        for comp_str in compositions:
            comp_dict = self.parse_composition(comp_str)
            elements_set.update(comp_dict.keys())
        self.element_list = sorted(list(elements_set))
        self.element_to_idx = {el: idx for idx, el in enumerate(self.element_list)}
        print(f"Found {len(self.element_list)} unique elements: {self.element_list}")
        
    def transform(self, compositions: List[str]) -> np.ndarray:
        """
        Transform composition strings into feature vectors.
        
        Args:
            compositions: List of composition strings
            
        Returns:
            2D numpy array of shape (n_samples, n_elements)
        """
        n_elements = len(self.element_list)
        feature_matrix = np.zeros((len(compositions), n_elements))
        
        for i, comp_str in enumerate(compositions):
            comp_dict = self.parse_composition(comp_str)
            for element, fraction in comp_dict.items():
                if element in self.element_to_idx:
                    idx = self.element_to_idx[element]
                    feature_matrix[i, idx] = fraction
                    
        return feature_matrix
    
    def fit_transform(self, compositions: List[str]) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(compositions)
        return self.transform(compositions)


def load_and_preprocess_data(csv_path: str, 
                            composition_col: str = 'composition',
                            target_cols: List[str] = ['CTvMPa', 'YoungsModulus'],
                            test_size: float = 0.2) -> Tuple:
    """
    Load CSV data and preprocess for neural network training.
    
    Args:
        csv_path: Path to CSV file
        composition_col: Name of composition column
        target_cols: List of target property columns
        test_size: Fraction of data for testing
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, parser, scalers)
    """
    print(f"\nLoading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    parser = CompositionParser()
    X = parser.fit_transform(df[composition_col].values)
    print(f"\nFeature matrix shape: {X.shape}")
    y = df[target_cols].values
    print(f"Target matrix shape: {y.shape}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    feature_scaler = StandardScaler()
    X_train = feature_scaler.fit_transform(X_train)
    X_test = feature_scaler.transform(X_test)
    target_scaler = StandardScaler()
    y_train = target_scaler.fit_transform(y_train)
    y_test = target_scaler.transform(y_test)
    
    scalers = {'feature': feature_scaler, 'target': target_scaler}
    
    return X_train, X_test, y_train, y_test, parser, scalers

class BaselineMLP(nn.Module):
    """Baseline Multi-Layer Perceptron for regression."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        """
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            output_dim: Number of output targets
        """
        super(BaselineMLP, self).__init__()
        
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)


class MLPWithBatchNorm(nn.Module):
    """MLP with Batch Normalization after each hidden layer."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        super(MLPWithBatchNorm, self).__init__()
        
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)


class AttentionLayer(nn.Module):
    """Attention mechanism to learn element importance."""
    
    def __init__(self, input_dim: int):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Tanh(),
            nn.Linear(input_dim, input_dim)
        )
        
    def forward(self, x):
        attention_weights = torch.softmax(self.attention(x), dim=1)
        attended = x * attention_weights
        return attended


class MLPWithAttention(nn.Module):
    """MLP with Batch Normalization and Attention mechanism."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int], output_dim: int):
        super(MLPWithAttention, self).__init__()
        self.attention = AttentionLayer(input_dim)
        
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        x = self.attention(x)
        return self.network(x)

def train_model(model: nn.Module, 
                train_loader: DataLoader, 
                val_loader: DataLoader,
                epochs: int = 100,
                learning_rate: float = 0.001,
                device: str = 'cpu') -> Dict:
    """
    Train a neural network model.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        device: Device to train on ('cpu' or 'cuda')
        
    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    return history


def evaluate_model(model: nn.Module, 
                   test_loader: DataLoader,
                   device: str = 'cpu') -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Evaluate model on test set.
    
    Args:
        model: Trained PyTorch model
        test_loader: Test data loader
        device: Device to evaluate on
        
    Returns:
        Tuple of (MSE, MAE, predictions, actuals)
    """
    model = model.to(device)
    model.eval()
    
    all_preds = []
    all_actuals = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            
            all_preds.append(outputs.cpu().numpy())
            all_actuals.append(y_batch.cpu().numpy())
    
    predictions = np.vstack(all_preds)
    actuals = np.vstack(all_actuals)
    
    mse = np.mean((predictions - actuals) ** 2)
    mae = np.mean(np.abs(predictions - actuals))
    
    return mse, mae, predictions, actuals


def plot_predictions(actuals: np.ndarray, 
                     predictions: np.ndarray,
                     target_names: List[str],
                     model_name: str):
    """
    Plot predicted vs actual values.
    
    Args:
        actuals: Actual target values
        predictions: Predicted target values
        target_names: Names of target properties
        model_name: Name of the model
    """
    n_targets = actuals.shape[1]
    fig, axes = plt.subplots(1, n_targets, figsize=(6*n_targets, 5))
    
    if n_targets == 1:
        axes = [axes]
    
    for i, (ax, target_name) in enumerate(zip(axes, target_names)):
        ax.scatter(actuals[:, i], predictions[:, i], alpha=0.6)
        min_val = min(actuals[:, i].min(), predictions[:, i].min())
        max_val = max(actuals[:, i].max(), predictions[:, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        
        ax.set_xlabel(f'Actual {target_name}')
        ax.set_ylabel(f'Predicted {target_name}')
        ax.set_title(f'{model_name} - {target_name}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{model_name.replace(" ", "_")}_predictions.png', dpi=150)
    print(f"Saved plot: {model_name.replace(' ', '_')}_predictions.png")
    plt.close()


def predict_from_composition(composition_str: str,
                            model: nn.Module,
                            parser: CompositionParser,
                            scalers: Dict,
                            target_names: List[str],
                            device: str = 'cpu') -> Dict[str, float]:
    """
    Predict material properties from composition string.
    
    Args:
        composition_str: Composition string (e.g., 'Al0.2TaTiV')
        model: Trained model
        parser: CompositionParser instance
        scalers: Dictionary with feature and target scalers
        target_names: List of target property names
        device: Device to run on
        
    Returns:
        Dictionary mapping property names to predicted values
    """
    X = parser.transform([composition_str])
    X_scaled = scalers['feature'].transform(X)
    X_tensor = torch.FloatTensor(X_scaled).to(device)
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_tensor).cpu().numpy()
    y_pred = scalers['target'].inverse_transform(y_pred_scaled)
    results = {name: float(value) for name, value in zip(target_names, y_pred[0])}
    
    return results

def create_sample_data(output_path: str = 'sample_materials.csv', n_samples: int = 500):
    """
    Create sample material data for demonstration.
    
    Args:
        output_path: Path to save CSV file
        n_samples: Number of samples to generate
    """
    np.random.seed(42)
    
    elements = ['Al', 'Ti', 'V', 'Cr', 'Fe', 'Co', 'Ni', 'Cu', 'Nb', 'Mo', 'Ta', 'W']
    
    compositions = []
    ctv_values = []
    youngs_values = []
    
    for _ in range(n_samples):
        n_elements = np.random.randint(3, 6)
        selected_elements = np.random.choice(elements, n_elements, replace=False)
        fractions = np.random.dirichlet(np.ones(n_elements))
        comp_str = ''.join([f"{el}{frac:.2f}" for el, frac in zip(selected_elements, fractions)])
        compositions.append(comp_str)
        weights = {'Al': 50, 'Ti': 100, 'V': 80, 'Cr': 90, 'Fe': 70, 
                  'Co': 85, 'Ni': 75, 'Cu': 60, 'Nb': 110, 'Mo': 95, 'Ta': 105, 'W': 120}
        
        ctv = sum([weights[el] * frac for el, frac in zip(selected_elements, fractions)])
        ctv += np.random.normal(0, 10)
        ctv_values.append(max(ctv, 0))
        
        youngs = sum([weights[el] * 2 * frac for el, frac in zip(selected_elements, fractions)])
        youngs += np.random.normal(0, 20)
        youngs_values.append(max(youngs, 0))
    
    df = pd.DataFrame({
        'composition': compositions,
        'CTvMPa': ctv_values,
        'YoungsModulus': youngs_values
    })
    
    df.to_csv(output_path, index=False)
    print(f"Created sample dataset: {output_path}")
    print(df.head())
    return output_path


def main():
    """Main execution function."""
    
    print("="*80)
    print("Material Properties Prediction using Neural Networks")
    print("="*80)
    CSV_PATH = 'cleaned_corrected_data.csv' 
    COMPOSITION_COL = 'Composition_mole_fraction'
    TARGET_COLS = ['CTvMPa'] 
    HIDDEN_DIMS = [128, 64, 32]
    EPOCHS = 100
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\nUsing device: {DEVICE}")
    try:
        test_df = pd.read_csv(CSV_PATH)
        print(f"\nFound dataset with columns: {test_df.columns.tolist()}")
    except FileNotFoundError:
        print(f"\nERROR: {CSV_PATH} not found!")
        print("Please update CSV_PATH in the main() function to point to your data file.")
        print("\nCreating sample data for demonstration...")
        CSV_PATH = create_sample_data(CSV_PATH)
    X_train, X_test, y_train, y_test, parser, scalers = load_and_preprocess_data(
        CSV_PATH, COMPOSITION_COL, TARGET_COLS
    )
    
    input_dim = X_train.shape[1]
    output_dim = y_train.shape[1]
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(y_train)
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.FloatTensor(y_test)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    results = {}
    print("\n" + "="*80)
    print("Training Model 1: Baseline MLP")
    print("="*80)
    
    model1 = BaselineMLP(input_dim, HIDDEN_DIMS, output_dim)
    print(f"Model architecture:\n{model1}\n")
    
    history1 = train_model(model1, train_loader, test_loader, EPOCHS, LEARNING_RATE, DEVICE)
    mse1, mae1, preds1, actuals1 = evaluate_model(model1, test_loader, DEVICE)
    
    print(f"\nBaseline MLP Results:")
    print(f"  MSE: {mse1:.4f}")
    print(f"  MAE: {mae1:.4f}")
    
    results['Baseline MLP'] = {'MSE': mse1, 'MAE': mae1, 'model': model1}
    preds1_orig = scalers['target'].inverse_transform(preds1)
    actuals1_orig = scalers['target'].inverse_transform(actuals1)
    plot_predictions(actuals1_orig, preds1_orig, TARGET_COLS, 'Baseline MLP')
    print("\n" + "="*80)
    print("Training Model 2: MLP with Batch Normalization")
    print("="*80)
    
    model2 = MLPWithBatchNorm(input_dim, HIDDEN_DIMS, output_dim)
    print(f"Model architecture:\n{model2}\n")
    
    history2 = train_model(model2, train_loader, test_loader, EPOCHS, LEARNING_RATE, DEVICE)
    mse2, mae2, preds2, actuals2 = evaluate_model(model2, test_loader, DEVICE)
    
    print(f"\nMLP with BatchNorm Results:")
    print(f"  MSE: {mse2:.4f}")
    print(f"  MAE: {mae2:.4f}")
    
    results['MLP + BatchNorm'] = {'MSE': mse2, 'MAE': mae2, 'model': model2}
    
    preds2_orig = scalers['target'].inverse_transform(preds2)
    actuals2_orig = scalers['target'].inverse_transform(actuals2)
    plot_predictions(actuals2_orig, preds2_orig, TARGET_COLS, 'MLP with BatchNorm')
    print("\n" + "="*80)
    print("Training Model 3: MLP with BatchNorm and Attention")
    print("="*80)
    
    model3 = MLPWithAttention(input_dim, HIDDEN_DIMS, output_dim)
    print(f"Model architecture:\n{model3}\n")
    
    history3 = train_model(model3, train_loader, test_loader, EPOCHS, LEARNING_RATE, DEVICE)
    mse3, mae3, preds3, actuals3 = evaluate_model(model3, test_loader, DEVICE)
    
    print(f"\nMLP with Attention Results:")
    print(f"  MSE: {mse3:.4f}")
    print(f"  MAE: {mae3:.4f}")
    
    results['MLP + BatchNorm + Attention'] = {'MSE': mse3, 'MAE': mae3, 'model': model3}
    
    preds3_orig = scalers['target'].inverse_transform(preds3)
    actuals3_orig = scalers['target'].inverse_transform(actuals3)
    plot_predictions(actuals3_orig, preds3_orig, TARGET_COLS, 'MLP with Attention')
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    print(f"{'Model':<35} {'MSE':<12} {'MAE':<12}")
    print("-"*80)
    for model_name, metrics in results.items():
        print(f"{model_name:<35} {metrics['MSE']:<12.4f} {metrics['MAE']:<12.4f}")
    best_model_name = min(results.keys(), key=lambda k: results[k]['MSE'])
    best_model = results[best_model_name]['model']
    print(f"\nBest Model: {best_model_name}")
    print("\n" + "="*80)
    print("USER INPUT PREDICTION")
    print("="*80)
    test_compositions = ['Al0.2TaTiV', 'Fe0.3Co0.3Ni0.4', 'CrMoNbTaW']
    
    print(f"\nPredicting properties for example compositions using {best_model_name}:\n")
    
    for comp in test_compositions:
        try:
            predictions = predict_from_composition(
                comp, best_model, parser, scalers, TARGET_COLS, DEVICE
            )
            print(f"Composition: {comp}")
            for prop_name, prop_value in predictions.items():
                print(f"  {prop_name}: {prop_value:.2f}")
            print()
        except Exception as e:
            print(f"Error predicting {comp}: {e}\n")
    print("="*80)
    print("Enter your own composition for prediction (or 'quit' to exit)")
    print("Example format: Al0.2TaTiV or Fe0.33Co0.33Ni0.34")
    print("="*80)
    
    while True:
        user_input = input("\nEnter composition: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Exiting prediction mode.")
            break
        
        if not user_input:
            continue
            
        try:
            predictions = predict_from_composition(
                user_input, best_model, parser, scalers, TARGET_COLS, DEVICE
            )
            print(f"\nPredicted properties for '{user_input}':")
            for prop_name, prop_value in predictions.items():
                print(f"  {prop_name}: {prop_value:.2f}")
        except Exception as e:
            print(f"Error: {e}")
            print("Please check your composition format.")
    torch.save({
        'model_state_dict': best_model.state_dict(),
        'model_name': best_model_name,
        'parser': parser,
        'scalers': scalers,
        'target_cols': TARGET_COLS
    }, 'best_model.pth')
    print("\nBest model saved to 'best_model.pth'")
    
    print("\n" + "="*80)
    print("Training and evaluation complete!")
    print("="*80)

if __name__ == "__main__":
    main()
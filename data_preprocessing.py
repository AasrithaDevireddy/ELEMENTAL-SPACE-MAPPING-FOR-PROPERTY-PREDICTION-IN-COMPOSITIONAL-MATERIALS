import pandas as pd
import numpy as np
from scipy.stats import entropy

# Atomic properties dictionary
ATOMIC_PROPERTIES = {
    'Al': {'number': 13, 'mass': 26.98, 'electronegativity': 1.61, 'radius': 143, 'melting_point': 933, 'density': 2.70},
    'C': {'number': 6, 'mass': 12.01, 'electronegativity': 2.55, 'radius': 70, 'melting_point': 3823, 'density': 2.27},
    'Co': {'number': 27, 'mass': 58.93, 'electronegativity': 1.88, 'radius': 125, 'melting_point': 1768, 'density': 8.90},
    'Cr': {'number': 24, 'mass': 52.00, 'electronegativity': 1.66, 'radius': 128, 'melting_point': 2180, 'density': 7.15},
    'Hf': {'number': 72, 'mass': 178.49, 'electronegativity': 1.30, 'radius': 159, 'melting_point': 2506, 'density': 13.31},
    'Mo': {'number': 42, 'mass': 95.95, 'electronegativity': 2.16, 'radius': 139, 'melting_point': 2896, 'density': 10.28},
    'Nb': {'number': 41, 'mass': 92.91, 'electronegativity': 1.60, 'radius': 146, 'melting_point': 2750, 'density': 8.57},
    'Si': {'number': 14, 'mass': 28.09, 'electronegativity': 1.90, 'radius': 117, 'melting_point': 1687, 'density': 2.33},
    'Ta': {'number': 73, 'mass': 180.95, 'electronegativity': 1.50, 'radius': 146, 'melting_point': 3290, 'density': 16.65},
    'Ti': {'number': 22, 'mass': 47.87, 'electronegativity': 1.54, 'radius': 147, 'melting_point': 1941, 'density': 4.51},
    'V': {'number': 23, 'mass': 50.94, 'electronegativity': 1.63, 'radius': 134, 'melting_point': 2183, 'density': 6.00},
    'W': {'number': 74, 'mass': 183.84, 'electronegativity': 2.36, 'radius': 139, 'melting_point': 3695, 'density': 19.25},
    'Zr': {'number': 40, 'mass': 91.22, 'electronegativity': 1.33, 'radius': 160, 'melting_point': 2128, 'density': 6.52}
}

def calculate_mixing_entropy(composition_dict):
    """Calculate configurational mixing entropy"""
    fractions = np.array([v for v in composition_dict.values() if v > 0])
    if len(fractions) == 0:
        return 0
    return -np.sum(fractions * np.log(fractions))

def calculate_delta_parameter(composition_dict, property_name):
    """Calculate delta parameter for atomic size mismatch"""
    elements = [k for k, v in composition_dict.items() if v > 0]
    fractions = np.array([composition_dict[e] for e in elements])
    properties = np.array([ATOMIC_PROPERTIES[e][property_name] for e in elements])
    
    avg_property = np.sum(fractions * properties)
    delta = np.sqrt(np.sum(fractions * ((properties - avg_property) / avg_property) ** 2))
    return delta * 100

def engineer_features(row):
    """Engineer features from composition"""
    elements = ['Al', 'C', 'Co', 'Cr', 'Hf', 'Mo', 'Nb', 'Si', 'Ta', 'Ti', 'V', 'W', 'Zr']
    
    # Create composition dictionary
    composition = {elem: row[elem] for elem in elements if row[elem] > 0}
    
    if not composition:
        return pd.Series({
            'avg_atomic_number': 0, 'avg_atomic_mass': 0, 'avg_electronegativity': 0,
            'avg_atomic_radius': 0, 'avg_melting_point': 0, 'avg_density': 0,
            'mixing_entropy': 0, 'delta_atomic_radius': 0, 'delta_electronegativity': 0,
            'num_elements': 0, 'max_fraction': 0, 'min_fraction': 0, 'fraction_std': 0
        })
    
    # Calculate weighted averages
    fractions = np.array(list(composition.values()))
    elements_present = list(composition.keys())
    
    avg_atomic_number = sum(composition[e] * ATOMIC_PROPERTIES[e]['number'] for e in elements_present)
    avg_atomic_mass = sum(composition[e] * ATOMIC_PROPERTIES[e]['mass'] for e in elements_present)
    avg_electronegativity = sum(composition[e] * ATOMIC_PROPERTIES[e]['electronegativity'] for e in elements_present)
    avg_atomic_radius = sum(composition[e] * ATOMIC_PROPERTIES[e]['radius'] for e in elements_present)
    avg_melting_point = sum(composition[e] * ATOMIC_PROPERTIES[e]['melting_point'] for e in elements_present)
    avg_density = sum(composition[e] * ATOMIC_PROPERTIES[e]['density'] for e in elements_present)
    
    # Calculate derived features
    mixing_entropy = calculate_mixing_entropy(composition)
    delta_atomic_radius = calculate_delta_parameter(composition, 'radius')
    delta_electronegativity = calculate_delta_parameter(composition, 'electronegativity')
    
    # Composition statistics
    num_elements = len(elements_present)
    max_fraction = max(fractions)
    min_fraction = min(fractions)
    fraction_std = np.std(fractions)
    
    return pd.Series({
        'avg_atomic_number': avg_atomic_number,
        'avg_atomic_mass': avg_atomic_mass,
        'avg_electronegativity': avg_electronegativity,
        'avg_atomic_radius': avg_atomic_radius,
        'avg_melting_point': avg_melting_point,
        'avg_density': avg_density,
        'mixing_entropy': mixing_entropy,
        'delta_atomic_radius': delta_atomic_radius,
        'delta_electronegativity': delta_electronegativity,
        'num_elements': num_elements,
        'max_fraction': max_fraction,
        'min_fraction': min_fraction,
        'fraction_std': fraction_std
    })

def load_and_preprocess_data(filepath):
    """Load and preprocess the dataset"""
    # Load data
    df = pd.read_csv(filepath)
    
    # Engineer features
    engineered_features = df.apply(engineer_features, axis=1)
    
    # Combine original and engineered features
    elements = ['Al', 'C', 'Co', 'Cr', 'Hf', 'Mo', 'Nb', 'Si', 'Ta', 'Ti', 'V', 'W', 'Zr']
    X = pd.concat([df[elements], engineered_features], axis=1)
    y = df['CTvMPa']
    
    return X, y, df

def parse_composition(composition_str):
    """Parse composition string like 'Al0.25MoNbTiV' into fractions"""
    import re
    elements = ['Al', 'C', 'Co', 'Cr', 'Hf', 'Mo', 'Nb', 'Si', 'Ta', 'Ti', 'V', 'W', 'Zr']
    
    composition = {elem: 0.0 for elem in elements}
    
    # Parse the composition string
    pattern = r'([A-Z][a-z]?)(\d*\.?\d*)'
    matches = re.findall(pattern, composition_str)
    
    element_fractions = {}
    for elem, frac in matches:
        if elem in elements:
            element_fractions[elem] = float(frac) if frac else 1.0
    
    # Normalize to sum to 1
    total = sum(element_fractions.values())
    if total > 0:
        for elem in element_fractions:
            composition[elem] = element_fractions[elem] / total
    
    return composition

def prepare_input_features(composition_str):
    """Prepare features for prediction from composition string"""
    composition = parse_composition(composition_str)
    
    # Create a DataFrame row
    elements = ['Al', 'C', 'Co', 'Cr', 'Hf', 'Mo', 'Nb', 'Si', 'Ta', 'Ti', 'V', 'W', 'Zr']
    row_data = {elem: composition[elem] for elem in elements}
    df_row = pd.DataFrame([row_data])
    
    # Engineer features
    engineered = df_row.apply(engineer_features, axis=1)
    
    # Combine features
    X_input = pd.concat([df_row, engineered], axis=1)
    
    return X_input, composition

if __name__ == "__main__":
    # Test the preprocessing
    X, y, df = load_and_preprocess_data('template_compositions_noindex.csv')
    print("Data shape:", X.shape)
    print("\nFeature columns:", X.columns.tolist())
    print("\nFirst few rows of engineered features:")
    print(X.head())
    print("\nTarget statistics:")
    print(y.describe())
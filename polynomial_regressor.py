import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import joblib
from data_preprocessing import load_and_preprocess_data, prepare_input_features

class PolynomialRegressionModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.poly_features = None
        self.feature_names = None
        
    def train(self, X, y, tune_hyperparameters=False):
        """Train Polynomial Regression model with optional hyperparameter tuning"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.feature_names = X.columns.tolist()
        
        if tune_hyperparameters:
            print("Tuning hyperparameters...")
            param_grid = {
                'poly__degree': [2, 3],
                'ridge__alpha': [0.001, 0.01, 0.1, 1, 10, 100]
            }
            
            pipeline = Pipeline([
                ('poly', PolynomialFeatures()),
                ('ridge', Ridge())
            ])
            
            grid_search = GridSearchCV(
                pipeline, param_grid, cv=5,
                scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=1
            )
            
            grid_search.fit(X_train_scaled, y_train)
            self.model = grid_search.best_estimator_
            self.poly_features = self.model.named_steps['poly']
            
            print("\nBest parameters:", grid_search.best_params_)
        else:
            # Use optimized default parameters
            self.poly_features = PolynomialFeatures(degree=2, include_bias=False)
            X_train_poly = self.poly_features.fit_transform(X_train_scaled)
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_train_poly, y_train)
            
            self.model = Pipeline([
                ('poly', self.poly_features),
                ('ridge', ridge)
            ])
        
        # Evaluate
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        train_metrics = self._calculate_metrics(y_train, y_pred_train)
        test_metrics = self._calculate_metrics(y_test, y_pred_test)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train_scaled, y_train,
            cv=5, scoring='neg_mean_squared_error'
        )
        cv_rmse = np.sqrt(-cv_scores.mean())
        
        print("\n" + "="*60)
        print("Polynomial Regression Model Performance")
        print("="*60)
        print(f"Training Metrics:")
        print(f"  MSE:  {train_metrics['mse']:.2f}")
        print(f"  RMSE: {train_metrics['rmse']:.2f}")
        print(f"  MAE:  {train_metrics['mae']:.2f}")
        print(f"  R²:   {train_metrics['r2']:.4f}")
        print(f"\nTest Metrics:")
        print(f"  MSE:  {test_metrics['mse']:.2f}")
        print(f"  RMSE: {test_metrics['rmse']:.2f}")
        print(f"  MAE:  {test_metrics['mae']:.2f}")
        print(f"  R²:   {test_metrics['r2']:.4f}")
        print(f"\nCross-Validation RMSE: {cv_rmse:.2f}")
        print("="*60)
        
        return train_metrics, test_metrics
    
    def _calculate_metrics(self, y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_composition(self, composition_str):
        X_input, composition = prepare_input_features(composition_str)
        prediction = self.predict(X_input)[0]
        return prediction, composition
    
    def save(self, filepath='polynomial_regression_model.pkl'):
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'poly_features': self.poly_features,
            'feature_names': self.feature_names
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath='polynomial_regression_model.pkl'):
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.poly_features = data['poly_features']
        self.feature_names = data['feature_names']
        print(f"Model loaded from {filepath}")

def main():
    # Load data
    print("Loading and preprocessing data...")
    X, y, df = load_and_preprocess_data('template_compositions_noindex.csv')
    
    # Train model
    model = PolynomialRegressionModel()
    model.train(X, y, tune_hyperparameters=False)
    
    # Save model
    model.save('polynomial_regression_model.pkl')
    
    # Interactive prediction loop
    print("\n" + "="*60)
    print("Test Prediction (User Input)")
    print("="*60)
    
    while True:
        test_composition = input("Enter the composition (or type 'exit' to quit): ").strip()
        if test_composition.lower() == 'exit':
            print("Exiting prediction loop.")
            break
        
        try:
            prediction, composition = model.predict_composition(test_composition)
        except Exception as e:
            print(f"Error processing composition: {e}")
            continue
        
        print(f"\nComposition: {test_composition}")
        print(f"Predicted CTvMPa: {prediction:.4f}")
        print("\nNormalized composition:")
        for elem, frac in composition.items():
            if frac > 0:
                print(f"  {elem}: {frac:.4f}")
        print("="*60)

if __name__ == "__main__":
    main()

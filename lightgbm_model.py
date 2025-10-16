import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
from data_preprocessing import load_and_preprocess_data, prepare_input_features

class LightGBMModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def train(self, X, y, tune_hyperparameters=False):
        """Train LightGBM model with optional hyperparameter tuning"""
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
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [3, 5, 7, 9, -1],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'num_leaves': [31, 50, 100, 150],
                'min_child_samples': [20, 30, 50],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0]
            }
            
            lgb_model = lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
            
            grid_search = GridSearchCV(
                lgb_model, param_grid, cv=5,
                scoring='neg_mean_squared_error',
                n_jobs=-1, verbose=1
            )
            
            grid_search.fit(X_train_scaled, y_train)
            self.model = grid_search.best_estimator_
            
            print("\nBest parameters:", grid_search.best_params_)
        else:
            # Use optimized default parameters
            self.model = lgb.LGBMRegressor(
                n_estimators=300,
                max_depth=7,
                learning_rate=0.05,
                num_leaves=100,
                min_child_samples=20,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            self.model.fit(X_train_scaled, y_train)
        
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
        print("LightGBM Model Performance")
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
        """Calculate evaluation metrics"""
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        return {'mse': mse, 'rmse': rmse, 'mae': mae, 'r2': r2}
    
    def predict(self, X):
        """Make predictions"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_composition(self, composition_str):
        """Predict from composition string"""
        X_input, composition = prepare_input_features(composition_str)
        prediction = self.predict(X_input)[0]
        
        return prediction, composition
    
    def get_feature_importance(self, top_n=10):
        """Get feature importance"""
        importance = self.model.feature_importances_
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance.head(top_n)
    
    def save(self, filepath='lightgbm_model.pkl'):
        """Save model"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath='lightgbm_model.pkl'):
        """Load model"""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        print(f"Model loaded from {filepath}")

def main():
    # Load data
    print("Loading and preprocessing data...")
    X, y, df = load_and_preprocess_data('template_compositions_noindex.csv')
    
    # Train model
    model = LightGBMModel()
    model.train(X, y, tune_hyperparameters=False)
    
    # Save model
    model.save('lightgbm_model.pkl')
    
    # Feature importance
    print("\nTop 10 Important Features:")
    print(model.get_feature_importance())
    
    # Test prediction with user input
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

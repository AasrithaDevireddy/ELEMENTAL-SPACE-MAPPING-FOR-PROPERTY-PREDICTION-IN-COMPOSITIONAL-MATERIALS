import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import joblib
from data_preprocessing import load_and_preprocess_data, prepare_input_features

class KMeansClusteringModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.optimal_k = None
        
    def find_optimal_clusters(self, X, max_k=10):
        """Find optimal number of clusters using silhouette score"""
        X_scaled = self.scaler.fit_transform(X)
        
        inertias = []
        silhouette_scores = []
        K_range = range(2, max_k + 1)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
        
        optimal_idx = np.argmax(silhouette_scores)
        self.optimal_k = K_range[optimal_idx]
        
        print(f"\nOptimal number of clusters: {self.optimal_k}")
        print(f"Silhouette Score at optimal k: {silhouette_scores[optimal_idx]:.4f}")
        
        return K_range, inertias, silhouette_scores
    
    def train(self, X, n_clusters=None):
        """Train K-Means clustering model"""
        X_scaled = self.scaler.fit_transform(X)
        self.feature_names = X.columns.tolist()
        
        if n_clusters is None:
            print("Finding optimal number of clusters...")
            self.find_optimal_clusters(X)
            n_clusters = self.optimal_k
        
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = self.model.fit_predict(X_scaled)
        
        silhouette = silhouette_score(X_scaled, labels)
        davies_bouldin = davies_bouldin_score(X_scaled, labels)
        calinski_harabasz = calinski_harabasz_score(X_scaled, labels)
        
        print("\n" + "="*60)
        print("K-Means Clustering Performance")
        print("="*60)
        print(f"Number of Clusters: {n_clusters}")
        print(f"Silhouette Score: {silhouette:.4f}")
        print(f"Davies-Bouldin Index: {davies_bouldin:.4f}")
        print(f"Calinski-Harabasz Score: {calinski_harabasz:.2f}")
        print(f"\nCluster sizes:")
        unique, counts = np.unique(labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            print(f"  Cluster {cluster}: {count} samples")
        print("="*60)
        
        return labels
    
    def predict(self, X):
        """Predict cluster labels"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_composition(self, composition_str):
        """Predict cluster from composition string"""
        X_input, composition = prepare_input_features(composition_str)
        cluster = self.predict(X_input)[0]
        return cluster, composition
    
    def save(self, filepath='kmeans_model.pkl'):
        """Save model"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'optimal_k': self.optimal_k
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath='kmeans_model.pkl'):
        """Load model"""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.optimal_k = data['optimal_k']
        print(f"Model loaded from {filepath}")

def main():
    print("Loading and preprocessing data...")
    X, y, df = load_and_preprocess_data('template_compositions_noindex.csv')
    
    model = KMeansClusteringModel()
    model.train(X)
    model.save('kmeans_model.pkl')
    
    print("\n" + "="*60)
    print("K-Means Prediction (User Input)")
    print("="*60)
    
    while True:
        test_composition = input("Enter the composition (or type 'exit' to quit): ").strip()
        if test_composition.lower() == 'exit':
            print("Exiting prediction loop.")
            break
        
        try:
            cluster, composition = model.predict_composition(test_composition)
        except Exception as e:
            print(f"Error processing composition: {e}")
            continue
        
        print(f"\nComposition: {test_composition}")
        print(f"Predicted Cluster: {cluster}")
        print("\nNormalized composition:")
        for elem, frac in composition.items():
            if frac > 0:
                print(f"  {elem}: {frac:.4f}")
        print("="*60)

if __name__ == "__main__":
    main()

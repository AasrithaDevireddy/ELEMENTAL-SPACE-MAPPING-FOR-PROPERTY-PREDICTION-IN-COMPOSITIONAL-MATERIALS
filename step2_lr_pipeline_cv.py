import argparse
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

def main(csv_path, target, folds, seed):
    df = pd.read_csv(csv_path)
    X = df.drop(columns=[target]).values
    y = df[target].values
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    pipe = make_pipeline(StandardScaler(), LinearRegression())

    mae_scores = -cross_val_score(pipe, X, y, cv=kf, scoring='neg_mean_absolute_error', n_jobs=1)
    r2_scores  =  cross_val_score(pipe, X, y, cv=kf, scoring='r2', n_jobs=1)

    print(f"LR (pipeline)  MAE: {mae_scores.mean():.6f}  +/- {mae_scores.std():.6f}")
    print(f"LR (pipeline)   R2: {r2_scores.mean():.6f}  +/- {r2_scores.std():.6f}")
    # show per-fold for transparency
    print("Per-fold MAE:", np.round(mae_scores,4).tolist())
    print("Per-fold R2: ", np.round(r2_scores,4).tolist())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="template_clr_plus_features_clean2.csv")
    parser.add_argument("--target", type=str, default="CTvMPa")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.csv, args.target, args.folds, args.seed)

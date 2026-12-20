"""
AI system for early detection of microbial contamination in drinking water
(Najaf, Iraq) - implementation of the pipeline described in the paper.

Pipeline:
  1. Load real data (CSV) or generate synthetic data matching Table 2 of the paper
  2. Stratified 80/20 split -> median imputation + StandardScaler fitted on TRAIN only
  3. Models: Random Forest (GridSearchCV), SVM-RBF (GridSearchCV),
             XGBoost (Optuna, 80 trials), DNN (Keras, small + early stopping)
  4. Metrics: Accuracy, Sensitivity, Specificity, Precision, F1, AUC-ROC, MCC
  5. McNemar test (XGBoost vs RF), feature importance (gain), plots

Install:
  pip install numpy pandas scikit-learn xgboost optuna tensorflow matplotlib scipy

Usage:
  python water_contamination_ml.py                    # synthetic data
  python water_contamination_ml.py --csv my_data.csv  # real data
  python water_contamination_ml.py --quick            # fast test run

Real CSV columns required:
  Temperature, pH, Turbidity, DissolvedOxygen, ResidualChlorine, Conductivity, TCC
  (TCC = total coliform count in CFU/100 mL; label = 1 if TCC > 0 else 0)
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
FEATURES = ["Temperature", "pH", "Turbidity", "DissolvedOxygen",
            "ResidualChlorine", "Conductivity"]


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def generate_synthetic_data(seed=SEED):
    """
    Synthetic dataset that mimics the paper (NOT real measurements):
      - 500 samples: urban 220, semi-urban 160, tanker 120
      - contamination: urban 28.6%, tanker 63.3%, total 206 (41.2%)
      - per-class mean/SD from Table 2, clipped to ranges in Table 1
      - ~2.4% missing values
    """
    rng = np.random.default_rng(seed)

    # (n, n_contaminated) per source -> 63 + 67 + 76 = 206 contaminated
    sources = {"urban": (220, 63), "semi_urban": (160, 67), "tanker": (120, 76)}

    # (mean, sd) for non-contaminated / contaminated  (Table 2)
    stats = {
        "Temperature":      ((22.1, 3.4),  (24.2, 4.1),  (18.2, 34.7)),
        "pH":               ((7.4, 0.3),   (7.0, 0.5),   (6.2, 8.8)),
        "Turbidity":        ((0.71, 0.38), (5.14, 2.63), (0.1, 12.6)),
        "DissolvedOxygen":  ((7.0, 0.8),   (5.6, 1.4),   (3.2, 9.1)),
        "ResidualChlorine": ((0.44, 0.17), (0.07, 0.05), (0.0, 0.89)),
        "Conductivity":     ((890, 280),   (1340, 490),  (312, 2840)),
    }

    rows = []
    for source, (n, n_pos) in sources.items():
        labels = np.array([1] * n_pos + [0] * (n - n_pos))
        for y in labels:
            row = {"Source": source, "Label": int(y)}
            for f, (neg, pos, (lo, hi)) in stats.items():
                mu, sd = pos if y == 1 else neg
                row[f] = float(np.clip(rng.normal(mu, sd), lo, hi))
            # coliform count: 0 if clean, otherwise 1..280
            row["TCC"] = int(np.clip(rng.lognormal(3.0, 1.0), 1, 280)) if y else 0
            rows.append(row)

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)

    # ~2.4% missing values in the features
    mask = rng.random((len(df), len(FEATURES))) < 0.024
    df[FEATURES] = df[FEATURES].mask(mask)
    return df


def load_data(csv_path=None):
    if csv_path:
        df = pd.read_csv(csv_path)
        df["Label"] = (df["TCC"] > 0).astype(int)
        return df
    return generate_synthetic_data()


# --------------------------------------------------------------------------
# 2. Metrics
# --------------------------------------------------------------------------
def evaluate(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred),
        "AUC-ROC": roc_auc_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


def mcnemar_test(y_true, pred_a, pred_b):
    """McNemar test with continuity correction (chi2, df=1)."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return stat, 1 - chi2.cdf(stat, 1)


# --------------------------------------------------------------------------
# 3. Models
# --------------------------------------------------------------------------
def train_random_forest(X_tr, y_tr, quick=False):
    grid = {
        "n_estimators": [100] if quick else [100, 200, 300],
        "max_depth": [5, None] if quick else [5, 10, 15, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }
    gs = GridSearchCV(RandomForestClassifier(random_state=SEED, n_jobs=-1),
                      grid, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                      n_jobs=-1)
    gs.fit(X_tr, y_tr)
    print(f"[RF]  best params: {gs.best_params_}")
    return gs.best_estimator_


def train_svm(X_tr, y_tr, quick=False):
    grid = {"C": np.logspace(-1, 2, 4 if quick else 7),
            "gamma": np.logspace(-3, 0, 4 if quick else 7)}
    gs = GridSearchCV(SVC(kernel="rbf", probability=True, random_state=SEED),
                      grid, scoring="roc_auc",
                      cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                      n_jobs=-1)
    gs.fit(X_tr, y_tr)
    print(f"[SVM] best params: {gs.best_params_}")
    return gs.best_estimator_


def train_xgboost(X_tr, y_tr, n_trials=80):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),   # L1
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),  # L2
        }
        model = XGBClassifier(**params, eval_metric="logloss",
                              random_state=SEED, n_jobs=-1)
        return cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    print(f"[XGB] best CV AUC={study.best_value:.3f}  params={study.best_params}")

    model = XGBClassifier(**study.best_params, eval_metric="logloss",
                          importance_type="gain", random_state=SEED, n_jobs=-1)
    model.fit(X_tr, y_tr)
    return model


class KerasDNN:
    """Compact DNN (small layers + dropout + L2 + early stopping) for ~400 samples."""

    def __init__(self, n_features, epochs=200):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, regularizers
        tf.random.set_seed(SEED)
        keras.utils.set_random_seed(SEED)
        self.epochs = epochs
        self.keras = keras
        self.model = keras.Sequential([
            layers.Input(shape=(n_features,)),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-3)),
            layers.Dropout(0.3),
            layers.Dense(16, activation="relu", kernel_regularizer=regularizers.l2(1e-3)),
            layers.Dropout(0.2),
            layers.Dense(1, activation="sigmoid"),
        ])
        self.model.compile(optimizer=keras.optimizers.Adam(1e-3),
                           loss="binary_crossentropy", metrics=["accuracy"])
        self.history = None

    def fit(self, X, y):
        es = self.keras.callbacks.EarlyStopping(monitor="val_loss", patience=20,
                                                restore_best_weights=True)
        self.history = self.model.fit(X, y, validation_split=0.2,
                                      epochs=self.epochs, batch_size=32,
                                      callbacks=[es], verbose=0)
        print(f"[DNN] stopped at epoch {len(self.history.history['loss'])}, "
              f"best epoch {int(np.argmin(self.history.history['val_loss'])) + 1}")
        return self

    def predict_proba(self, X):
        p = self.model.predict(X, verbose=0).ravel()
        return np.column_stack([1 - p, p])


class SklearnDNNFallback:
    """Used only if TensorFlow is not installed."""

    def __init__(self, *_, **__):
        from sklearn.neural_network import MLPClassifier
        self.model = MLPClassifier((32, 16), alpha=1e-3, early_stopping=True,
                                   max_iter=500, random_state=SEED)
        self.history = None

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# --------------------------------------------------------------------------
# 4. Plots
# --------------------------------------------------------------------------
def make_plots(out_dir, y_te, probs, results, xgb_model, dnn):
    os.makedirs(out_dir, exist_ok=True)
    names = list(results.index)

    # ROC curves
    plt.figure(figsize=(6, 5))
    for n in names:
        fpr, tpr, _ = roc_curve(y_te, probs[n])
        plt.plot(fpr, tpr, label=f"{n} (AUC={results.loc[n, 'AUC-ROC']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(f"{out_dir}/fig2_roc.png", dpi=200); plt.close()

    # Confusion matrix (XGBoost)
    r = results.loc["XGBoost"]
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]]).astype(int)
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    plt.xticks([0, 1], ["Clean", "Contaminated"]); plt.yticks([0, 1], ["Clean", "Contaminated"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix - XGBoost")
    plt.tight_layout(); plt.savefig(f"{out_dir}/fig3_confusion_xgb.png", dpi=200); plt.close()

    # Bar charts: accuracy, AUC, sensitivity vs specificity
    for metric, fname in [("Accuracy", "fig4_accuracy"), ("AUC-ROC", "fig5_auc")]:
        plt.figure(figsize=(6, 4))
        plt.bar(names, results[metric])
        plt.ylim(0.7, 1.0); plt.ylabel(metric); plt.title(f"{metric} comparison")
        plt.tight_layout(); plt.savefig(f"{out_dir}/{fname}.png", dpi=200); plt.close()

    x = np.arange(len(names)); w = 0.38
    plt.figure(figsize=(7, 4))
    plt.bar(x - w / 2, results["Sensitivity"], w, label="Sensitivity")
    plt.bar(x + w / 2, results["Specificity"], w, label="Specificity")
    plt.xticks(x, names); plt.ylim(0.6, 1.0); plt.legend()
    plt.title("Sensitivity vs Specificity"); plt.tight_layout()
    plt.savefig(f"{out_dir}/fig6_sens_spec.png", dpi=200); plt.close()

    # Radar chart
    metrics = ["Accuracy", "Sensitivity", "Specificity", "Precision", "F1-Score", "AUC-ROC"]
    ang = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    ang += ang[:1]
    fig = plt.figure(figsize=(6, 6)); ax = plt.subplot(111, polar=True)
    for n in names:
        vals = results.loc[n, metrics].tolist(); vals += vals[:1]
        ax.plot(ang, vals, label=n); ax.fill(ang, vals, alpha=0.08)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(metrics); ax.set_ylim(0.6, 1.0)
    ax.legend(loc="lower right", bbox_to_anchor=(1.2, 0)); plt.tight_layout()
    plt.savefig(f"{out_dir}/fig7_radar.png", dpi=200); plt.close()

    # Feature importance (XGBoost, gain)
    imp = pd.Series(xgb_model.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(6, 4)); imp.plot.barh()
    plt.xlabel("Importance (Gain)"); plt.title("XGBoost feature importance")
    plt.tight_layout(); plt.savefig(f"{out_dir}/fig8_feature_importance.png", dpi=200); plt.close()

    # DNN loss curves
    if getattr(dnn, "history", None) is not None:
        h = dnn.history.history
        plt.figure(figsize=(6, 4))
        plt.plot(h["loss"], label="train"); plt.plot(h["val_loss"], label="validation")
        plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("DNN loss curves")
        plt.tight_layout(); plt.savefig(f"{out_dir}/fig1_dnn_loss.png", dpi=200); plt.close()


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="path to real dataset (CSV)")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--quick", action="store_true", help="small grids / few trials")
    args = ap.parse_args()

    df = load_data(args.csv)
    X, y = df[FEATURES], df["Label"].values
    print(f"Samples: {len(df)} | contaminated: {y.sum()} ({y.mean():.1%}) | "
          f"missing: {X.isna().mean().mean():.1%}")

    # Stratified split FIRST (no leakage)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # Imputer + scaler fitted on train only
    imputer = SimpleImputer(strategy="median").fit(X_tr)
    scaler = StandardScaler().fit(imputer.transform(X_tr))
    X_tr_s = scaler.transform(imputer.transform(X_tr))
    X_te_s = scaler.transform(imputer.transform(X_te))

    # Train
    models = {
        "XGBoost": train_xgboost(X_tr_s, y_tr, n_trials=8 if args.quick else 80),
        "Random Forest": train_random_forest(X_tr_s, y_tr, args.quick),
        "DNN": None,
        "SVM": train_svm(X_tr_s, y_tr, args.quick),
    }
    try:
        dnn = KerasDNN(X_tr_s.shape[1]).fit(X_tr_s, y_tr)
    except ImportError:
        print("TensorFlow not found -> using sklearn MLP as DNN fallback")
        dnn = SklearnDNNFallback().fit(X_tr_s, y_tr)
    models["DNN"] = dnn

    # Evaluate on the same held-out test set
    rows, probs, preds = {}, {}, {}
    for name, m in models.items():
        p = m.predict_proba(X_te_s)[:, 1]
        pred = (p >= 0.5).astype(int)
        rows[name], probs[name], preds[name] = evaluate(y_te, pred, p), p, pred
    results = pd.DataFrame(rows).T
    results[["TN", "FP", "FN", "TP"]] = results[["TN", "FP", "FN", "TP"]].astype(int)

    pd.set_option("display.width", 200)
    print("\n=== Test-set performance (Table 3) ===")
    print(results.round(3).to_string())

    # Cross-validated AUC on training data (XGBoost vs RF)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for n in ["XGBoost", "Random Forest"]:
        auc = cross_val_score(models[n], X_tr_s, y_tr, cv=cv, scoring="roc_auc").mean()
        print(f"5-fold CV AUC ({n}): {auc:.3f}")

    # McNemar: XGBoost vs RF
    stat, pval = mcnemar_test(y_te, preds["XGBoost"], preds["Random Forest"])
    print(f"McNemar XGBoost vs RF: chi2(1)={stat:.2f}, p={pval:.3f}")

    # Feature importance (gain)
    imp = pd.Series(models["XGBoost"].feature_importances_, index=FEATURES)
    print("\n=== XGBoost feature importance (gain) ===")
    print(imp.sort_values(ascending=False).round(3).to_string())

    # Save outputs
    os.makedirs(args.out, exist_ok=True)
    results.round(4).to_csv(f"{args.out}/table3_performance.csv")
    imp.to_csv(f"{args.out}/table4_feature_importance.csv", header=["gain"])
    make_plots(args.out, y_te, probs, results, models["XGBoost"], dnn)
    print(f"\nTables and figures saved in: {args.out}/")


if __name__ == "__main__":
    main()

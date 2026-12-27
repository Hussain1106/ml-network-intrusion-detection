"""Training pipeline for the NIDS final year project.

Reproduces the experiments run on Kaggle (private notebook "FYP NIDS"):
CICIDS2017 -> cleaning -> correlation filter -> top-40 features -> scaling ->
Random Forest / XGBoost / LightGBM / MLP / Transformer comparison ->
Monte Carlo Dropout uncertainty -> DiCE counterfactual explanations.

Usage (Kaggle): attach dataset chethuhn/network-intrusion-dataset, then run.
Locally: set DATA_DIR to the folder with the 8 WorkingHours CSV files.
"""

import glob
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

DATA_DIR = os.environ.get(
    "DATA_DIR", "/kaggle/input/datasets/chethuhn/network-intrusion-dataset"
)
RANDOM_STATE = 42
results = {}


def evaluate(name, y_true, y_pred, train_minutes):
    results[name] = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Weighted F1": f1_score(y_true, y_pred, average="weighted"),
        "Macro F1": f1_score(y_true, y_pred, average="macro"),
        "Training time (min)": round(train_minutes, 2),
    }
    print(name, results[name])
    print(classification_report(y_true, y_pred, zero_division=0))


# ---------------------------------------------------------------- data prep
files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
frames = []
for f in files:
    part = pd.read_csv(f, low_memory=False)
    part.columns = [c.strip() for c in part.columns]
    frames.append(part)
df = pd.concat(frames, ignore_index=True)  # 2,830,743 x 79
df["Label"] = df["Label"].str.replace("�", "-", regex=False)
df = df[df["Label"] != "Infiltration"]  # only 36 rows; 14 classes remain
df = df.drop_duplicates()
df = df.replace([np.inf, -np.inf], np.nan).dropna()  # 2,520,762 x 79

X = df.drop(columns=["Label"])
y = LabelEncoder().fit_transform(df["Label"])  # BENIGN = 0
constant = [c for c in X.columns if X[c].nunique() <= 1]
X = X.drop(columns=constant)  # 70 features

# Split BEFORE feature selection/scaling to avoid data leakage.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Correlation filter fitted on training data only: 70 -> 47 features.
corr = X_train.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
redundant = [c for c in upper.columns if (upper[c] > 0.95).any()]
X_train = X_train.drop(columns=redundant)
X_test = X_test.drop(columns=redundant)

# Random Forest importance on a 400k training sample: top 40 features.
sample = X_train.sample(400_000, random_state=RANDOM_STATE)
rf_select = RandomForestClassifier(
    n_estimators=100, class_weight="balanced_subsample",
    n_jobs=-1, random_state=RANDOM_STATE,
)
rf_select.fit(sample, y_train[sample.index])
importance = pd.Series(rf_select.feature_importances_, index=X_train.columns)
top40 = importance.sort_values(ascending=False).head(40).index.tolist()
X_train, X_test = X_train[top40], X_test[top40]

scaler = StandardScaler().fit(X_train)  # train only
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)
# Clipped copy for LightGBM / neural models (scaled outliers reach ~1045).
X_train_c = np.clip(X_train_s, -10, 10)
X_test_c = np.clip(X_test_s, -10, 10)

balanced_w = compute_sample_weight("balanced", y_train)
# Square-root capped weights: full balanced weights break LightGBM because
# the rarest class has 9 training rows.
sqrt_w = np.minimum(np.sqrt(balanced_w / balanced_w.min()), 20)

# ------------------------------------------------------------- tree models
start = time.time()
rf = RandomForestClassifier(
    n_estimators=100, max_depth=25, class_weight="balanced_subsample",
    n_jobs=-1, random_state=RANDOM_STATE,
).fit(X_train_s, y_train)
evaluate("Random Forest", y_test, rf.predict(X_test_s), (time.time() - start) / 60)

from xgboost import XGBClassifier

start = time.time()
xgb = XGBClassifier(
    n_estimators=200, max_depth=8, learning_rate=0.1, subsample=0.8,
    colsample_bytree=0.8, tree_method="hist", objective="multi:softprob",
    n_jobs=-1, random_state=RANDOM_STATE,
).fit(X_train_s, y_train, sample_weight=balanced_w)
evaluate("XGBoost", y_test, xgb.predict(X_test_s), (time.time() - start) / 60)

from lightgbm import LGBMClassifier

start = time.time()
lgbm = LGBMClassifier(
    n_estimators=100, learning_rate=0.05, num_leaves=64,
    random_state=RANDOM_STATE, verbose=-1,
).fit(X_train_c, y_train, sample_weight=sqrt_w)
evaluate("LightGBM", y_test, lgbm.predict(X_test_c), (time.time() - start) / 60)

# ----------------------------------------------------------- neural models
import tensorflow as tf
from tensorflow.keras import layers, models

tf.random.set_seed(RANDOM_STATE)
mlp = models.Sequential([
    layers.Input(shape=(40,)),
    layers.Dense(256, activation="relu"), layers.Dropout(0.3),
    layers.Dense(128, activation="relu"), layers.Dropout(0.3),
    layers.Dense(64, activation="relu"), layers.Dropout(0.2),
    layers.Dense(14, activation="softmax"),
])
mlp.compile(optimizer=tf.keras.optimizers.Adam(0.001),
            loss="sparse_categorical_crossentropy", metrics=["accuracy"])
start = time.time()
mlp.fit(X_train_c, y_train, sample_weight=sqrt_w, batch_size=1024, epochs=20,
        validation_split=0.1,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
mlp_pred = mlp.predict(X_test_c, batch_size=1024).argmax(axis=1)
evaluate("MLP", y_test, mlp_pred, (time.time() - start) / 60)


def transformer_block(x):
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=16)(x, x)
    x = layers.LayerNormalization()(x + layers.Dropout(0.1)(attn))
    ff = layers.Dense(128, activation="relu")(x)
    ff = layers.Dense(64)(ff)
    return layers.LayerNormalization()(x + layers.Dropout(0.1)(ff))


inputs = layers.Input(shape=(40,))
tokens = layers.Reshape((40, 1))(inputs)
tokens = layers.Dense(64)(tokens)  # feature tokenizer
pos = layers.Embedding(40, 64)(tf.range(40))
x = tokens + pos
x = transformer_block(x)
x = transformer_block(x)
x = layers.GlobalAveragePooling1D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.2)(x)  # kept for Monte Carlo Dropout
outputs = layers.Dense(14, activation="softmax")(x)
transformer = models.Model(inputs, outputs)
transformer.compile(optimizer=tf.keras.optimizers.Adam(0.0005),
                    loss="sparse_categorical_crossentropy", metrics=["accuracy"])
start = time.time()
transformer.fit(X_train_c, y_train, sample_weight=sqrt_w, batch_size=1024,
                epochs=15, validation_split=0.1,
                callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
# Explicit batch size: default prediction batch appears to hang on 504k rows.
tr_pred = transformer.predict(X_test_c, batch_size=1024).argmax(axis=1)
evaluate("Transformer", y_test, tr_pred, (time.time() - start) / 60)

# ------------------------------------------------- Monte Carlo Dropout (30)
rng = np.random.default_rng(RANDOM_STATE)
idx = rng.choice(len(X_test_c), 50_000, replace=False)
X_mc, y_mc = X_test_c[idx], y_test[idx]
passes = []
for _ in range(30):
    batch_preds = [
        transformer(X_mc[i:i + 1024], training=True).numpy()
        for i in range(0, len(X_mc), 1024)
    ]
    passes.append(np.vstack(batch_preds))
passes = np.array(passes)  # 30 x 50000 x 14
mean_p = passes.mean(axis=0)
mc_pred = mean_p.argmax(axis=1)
confidence = mean_p.max(axis=1)
entropy = -(mean_p * np.log(mean_p + 1e-12)).sum(axis=1)
print("MC Accuracy", accuracy_score(y_mc, mc_pred))
print("Average confidence", confidence.mean(), "Average entropy", entropy.mean())
for coverage in (1.0, 0.9, 0.8):
    keep = np.argsort(confidence)[::-1][: int(coverage * len(y_mc))]
    print(f"Coverage {coverage} accuracy", accuracy_score(y_mc[keep], mc_pred[keep]))
print("Confidence correct", confidence[mc_pred == y_mc].mean(),
      "wrong", confidence[mc_pred != y_mc].mean())

# ------------------------------------------------------------ DiCE (XGBoost)
# Best model only. Requires: pip install dice-ml (Kaggle internet on).
import dice_ml

train_df = pd.DataFrame(X_train_s, columns=top40)
train_df["Label"] = y_train
data = dice_ml.Data(dataframe=train_df, continuous_features=top40, outcome_name="Label")
dice_model = dice_ml.Model(model=xgb, backend="sklearn")
explainer = dice_ml.Dice(data, dice_model, method="random")

test_df = pd.DataFrame(X_test_s, columns=top40)
test_df["Label"] = y_test
# One query each for DDoS, PortScan, DoS Hulk (class ids per LabelEncoder).
label_encoder = LabelEncoder().fit(df["Label"])
valid, changed = 0, []
for attack in ["DDoS", "PortScan", "DoS Hulk"]:
    cls = list(label_encoder.classes_).index(attack)
    query = test_df[test_df["Label"] == cls].head(1)[top40]
    cf = explainer.generate_counterfactuals(
        query, total_CFs=3, desired_class=0, verbose=False  # 0 = BENIGN
    )
    cf_df = cf.cf_examples_list[0].final_cfs_df
    for _, row in cf_df.iterrows():
        valid += int(row["Label"] == 0)
        changed.append(int((row[top40].values != query.values[0]).sum()))
print(f"DiCE validity {valid}/9, average changed features {np.mean(changed):.2f}/40")

# ------------------------------------------------------------- final table
comparison = pd.DataFrame(results).T
comparison.to_csv("final_comparison.csv")
print(comparison)

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

# PATH
DATA_PATH = "src/modul6/dataset/tabular.csv"
SAVE_PATH = "src/modul6/model/tabular_model.pkl"

os.makedirs("src/modul6/model", exist_ok=True)

# LOAD DATA
df = pd.read_csv(DATA_PATH)
print("[INFO] Dataset Loaded:")
print(df.head())

# SPLIT FEATURES & LABEL
X = df.drop("income_>50K", axis=1)
y = df["income_>50K"]

# PREPROCESSING
# - Encode kategori
# - Scaling numerik
cat_cols = X.select_dtypes(include=["object"]).columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns

# Encode categorical columns
encoders = {}
for col in cat_cols:
    enc = LabelEncoder()
    X[col] = enc.fit_transform(X[col].astype(str))
    encoders[col] = enc

# Scale numeric columns
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TRAIN MODEL (Random Forest)
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42
)

print("[INFO] Training model...")
model.fit(X_train, y_train)

# EVALUATION
y_pred = model.predict(X_test)

print("\n=== Evaluation Result ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# SAVE MODEL + PREPROCESSOR
model_package = {
    "model": model,
    "scaler": scaler,
    "encoders": encoders,
    "columns": X.columns.tolist()
}

joblib.dump(model_package, SAVE_PATH)

print(f"\n[SAVED] Model berhasil disimpan di: {SAVE_PATH}")
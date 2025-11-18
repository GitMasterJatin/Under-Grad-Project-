"""
train_bod_rnn.py

Train an LSTM to predict BOD 1 month (30 days) ahead from sensor time-series.

Assumptions:
- Input CSV (single file) with columns:
  date,time,station_id,station_name,BOD,COD,Chloride,Conductivity,Depth,Nitrate,DO,Water Level,TOC,Water Temp,Turbidity,pH,timestamp

- Provided path (edit if needed):
  /Users/jatinsharma/Desktop/untitled folder/station_data_raw_split/BH79_Road_bridge_on_Kosi__Kursela.csv

Outputs:
- models/bod_lstm.h5   -> trained Keras model
- models/bod_model.pkl -> dict with metadata (model_path, feature_names, scalers, lookback, horizon)

Run:
    python train_bod_rnn.py
"""
import os
import warnings
import joblib
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
from datetime import timedelta

# ML/NN
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

# -------------------------
# User / file paths & params
# -------------------------
INPUT_CSV = r"/Users/jatinsharma/Desktop/untitled folder/station_data_raw_split/BH79_Road_bridge_on_Kosi__Kursela.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Modeling hyperparams (you can tune)
LOOKBACK_DAYS = 60   # how many past days to use as input (sequence length)
HORIZON_DAYS = 30    # predict BOD HORIZON_DAYS ahead
RESAMPLE_FREQ = "D"  # daily frequency
TEST_SIZE = 0.15
VAL_SIZE = 0.12       # fraction of train used for validation (after test split)
BATCH_SIZE = 32
EPOCHS = 150
RANDOM_STATE = 42

# Features to use (attempt to match columns provided)
CANDIDATE_FEATURES = [
    "BOD", "COD", "Chloride", "Conductivity", "Depth", "Nitrate",
    "DO", "Water Level", "TOC", "Water Temp", "Turbidity", "pH"
]

# Column name synonyms mapping (if file uses other names)
COLUMN_ALIASES = {
    "water_temp": "Water Temp",
    "water_temp_c": "Water Temp",
    "water_level": "Water Level",
    "depth": "Depth",
    "conductivity": "Conductivity",
    "ec": "Conductivity",
    "chloride": "Chloride",
    "turbidity": "Turbidity",
    "ph": "pH",
    "do": "DO",
    "bod": "BOD",
    "cod": "COD",
    "nitrate": "Nitrate",
    "toc": "TOC",
    "timestamp": "timestamp",
}

# -------------------------
# Utility functions
# -------------------------
def load_and_parse(csv_path: str) -> pd.DataFrame:
    """Load CSV and produce a DataFrame with a datetime index named 'ds'."""
    df = pd.read_csv(csv_path, low_memory=False)
    # Strip column names
    df.columns = [c.strip() for c in df.columns]

    # try to parse datetime from 'timestamp' or ('date' + 'time')
    dt_col = None
    if 'timestamp' in df.columns:
        try:
            df['ds'] = pd.to_datetime(df['timestamp'], errors='coerce')
            dt_col = 'ds'
        except Exception:
            pass

    if dt_col is None:
        if 'date' in df.columns and 'time' in df.columns:
            df['ds'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str), errors='coerce')
            dt_col = 'ds'
        elif 'date' in df.columns:
            df['ds'] = pd.to_datetime(df['date'], errors='coerce')
            dt_col = 'ds'
        else:
            # fallback: try any column containing 'date' or 'time' in name
            for c in df.columns:
                if 'date' in c.lower() or 'time' in c.lower():
                    try:
                        df['ds'] = pd.to_datetime(df[c], errors='coerce')
                        dt_col = 'ds'
                        break
                    except Exception:
                        continue

    if 'ds' not in df.columns:
        raise ValueError("Couldn't find a datetime column. Make sure CSV has 'timestamp' or 'date'/'time'.")

    df = df.dropna(subset=['ds']).copy()
    df = df.sort_values('ds').reset_index(drop=True)
    df = df.set_index('ds')
    return df

def unify_column_names(df: pd.DataFrame) -> pd.DataFrame:
    # ensure we have columns as in CANDIDATE_FEATURES (case-insensitive)
    col_map = {}
    for c in df.columns:
        low = c.strip().lower()
        if low in COLUMN_ALIASES:
            col_map[c] = COLUMN_ALIASES[low]
        else:
            # match by lowering
            for alias_low, alias_canonical in COLUMN_ALIASES.items():
                if alias_low.lower() == low:
                    col_map[c] = alias_canonical
                    break
    # rename where mapped
    df = df.rename(columns=col_map)
    # coerce numeric for candidate features (if present)
    for f in CANDIDATE_FEATURES:
        if f in df.columns:
            df[f] = pd.to_numeric(df[f], errors='coerce')
    return df

def prepare_time_series(df: pd.DataFrame, features: List[str], resample_freq: str = "D") -> pd.DataFrame:
    """
    Resample to regular frequency (daily), interpolate missing sensor values,
    and return DataFrame containing the chosen features (and BOD).
    """
    df_sub = df.copy()
    # Ensure index is timezone-naive
    if df_sub.index.tz is not None:
        df_sub.index = df_sub.index.tz_convert(None)

    # resample to daily frequency (mean per day) then interpolate
    df_daily = df_sub[features].resample(resample_freq).mean()

    # if few points are missing, interpolate numeric columns
    df_daily = df_daily.interpolate(method='time', limit_direction='both', limit=7)

    # forward/backfill any remaining small gaps
    df_daily = df_daily.fillna(method='ffill').fillna(method='bfill')

    return df_daily

def make_sequences(df: pd.DataFrame, feature_cols: List[str], target_col: str,
                   lookback: int = 60, horizon: int = 30) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    """
    Build sequences X (samples, lookback, features) and y (samples,) where y is the target at t + horizon.
    Returns also the list of target timestamps for each y (i.e., the date of prediction).
    """
    arr = df[feature_cols].values
    dates = df.index.to_numpy()
    n = len(df)
    Xs = []
    ys = []
    y_dates = []
    for start in range(0, n - lookback - horizon + 1):
        end = start + lookback
        target_idx = end + horizon - 1  # predict value at this index
        x = arr[start:end, :]
        y = df[target_col].iloc[target_idx]
        if np.isnan(y):
            continue
        if np.isnan(x).any():
            # skip sequences containing NaNs (we did interpolation so should be rare)
            continue
        Xs.append(x)
        ys.append(y)
        y_dates.append(dates[target_idx])
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)
    return Xs, ys, y_dates

def build_lstm_model(input_shape: Tuple[int,int]) -> tf.keras.Model:
    model = Sequential()
    model.add(LSTM(128, activation='tanh', return_sequences=True, input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(LSTM(64, activation='tanh', return_sequences=False))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='linear'))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='mse', metrics=['mae'])
    return model

def train_and_evaluate(X, y, lookback, horizon, feature_cols) -> Dict:
    # train/test split (temporal aware -> split by index to avoid leakage)
    n_samples = X.shape[0]
    test_count = max(int(n_samples * TEST_SIZE), 1)
    val_count = max(int(n_samples * VAL_SIZE), 1)

    # Use last chunk as test, previous chunk as val
    train_end = n_samples - test_count - val_count
    val_end = n_samples - test_count

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    print(f"Samples -> total: {n_samples}, train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

    input_shape = (X.shape[1], X.shape[2])
    model = build_lstm_model(input_shape)

    # Callbacks
    es = EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)
    mcp = ModelCheckpoint(filepath=os.path.join(MODELS_DIR, "best_bod_lstm.h5"),
                          monitor='val_loss', save_best_only=True, save_weights_only=False)
    rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, min_lr=1e-6)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[es, mcp, rlr],
        verbose=2
    )

    # load best model
    model = load_model(os.path.join(MODELS_DIR, "best_bod_lstm.h5"))

    preds_test = model.predict(X_test).flatten()
    r2 = r2_score(y_test, preds_test) if len(y_test) > 1 else float('nan')
    rmse = mean_squared_error(y_test, preds_test, squared=False) if len(y_test) > 0 else float('nan')

    print(f"Test R2: {r2:.4f}, RMSE: {rmse:.4f}")

    results = {
        "model": model,
        "history": history,
        "r2_test": float(r2),
        "rmse_test": float(rmse),
        "train_counts": (len(X_train), len(X_val), len(X_test)),
        "preds_test": preds_test,
        "y_test": y_test
    }
    return results

# -------------------------
# Main execution
# -------------------------
def main():
    print("Loading CSV:", INPUT_CSV)
    df_raw = load_and_parse(INPUT_CSV)
    df_raw = unify_column_names(df_raw)

    # Ensure target present
    target_col = "BOD"
    if target_col not in df_raw.columns:
        raise ValueError(f"Target column '{target_col}' not found in CSV columns: {list(df_raw.columns)}")

    # Decide features to use (use candidate features if present)
    features_present = [f for f in CANDIDATE_FEATURES if f in df_raw.columns]
    # We'll use the target also as an input (lagged) so keep BOD in features
    features_for_model = [f for f in features_present]  # includes BOD
    print("Using features:", features_for_model)

    # Prepare daily timeseries
    df_ts = prepare_time_series(df_raw, features_for_model, resample_freq=RESAMPLE_FREQ)
    print(f"After resampling: {len(df_ts)} days from {df_ts.index.min().date()} to {df_ts.index.max().date()}")

    # Remove rows where target is missing for long run (we will still need sequence with target at horizon)
    # Build scalers (fit on training-like portion)
    # To avoid leakage, we'll do scaling after we split sequences below.

    # Build sequences
    lookback = LOOKBACK_DAYS
    horizon = HORIZON_DAYS
    X_all, y_all, y_dates = make_sequences(df_ts, feature_cols=features_for_model, target_col=target_col, lookback=lookback, horizon=horizon)
    if X_all.shape[0] == 0:
        raise RuntimeError("No training samples created. Check data density and chosen lookback/horizon values.")

    print(f"Total sequences created: {X_all.shape[0]}")

    # Split indices temporal (we already will split inside train_and_evaluate). But we must scale sensibly:
    # We'll fit scalers on training portion only (to avoid leakage). Use first 70% as training for scaler.
    n_samples = X_all.shape[0]
    train_end_idx = int(n_samples * (1.0 - TEST_SIZE - VAL_SIZE))
    train_end_idx = max(train_end_idx, 1)
    X_train_raw = X_all[:train_end_idx]  # shape (n_train, lookback, n_features)

    # Fit scaler on flattened training features
    n_features = X_all.shape[2]
    scaler = MinMaxScaler(feature_range=(0, 1))
    # reshape to (n_train * lookback, n_features)
    X_train_reshaped = X_train_raw.reshape(-1, n_features)
    scaler.fit(X_train_reshaped)

    # Apply scaler to all X sequences
    X_all_scaled = X_all.reshape(-1, n_features)
    X_all_scaled = scaler.transform(X_all_scaled)
    X_all_scaled = X_all_scaled.reshape(-1, lookback, n_features)

    # Scale targets (y) with a separate scaler (optional). We'll use StandardScaler for stability.
    y_train = y_all[:train_end_idx].reshape(-1, 1)
    y_scaler = StandardScaler()
    y_scaler.fit(y_train)
    y_all_scaled = y_scaler.transform(y_all.reshape(-1, 1)).flatten()

    # Train & evaluate using scaled X and scaled y (Note: we will inverse transform predictions later)
    results = train_and_evaluate(X_all_scaled, y_all_scaled, lookback, horizon, features_for_model)

    # Save model (Keras .h5)
    model_path = os.path.join(MODELS_DIR, "bod_lstm.h5")
    results['model'].save(model_path)
    print("Saved LSTM model to:", model_path)

    # Save a small metadata package so Streamlit or other code can load:
    # We'll save scalers (MinMaxScaler and StandardScaler) and feature list and lookback/horizon info.
    meta = {
        "model_path": model_path,
        "feature_names": features_for_model,
        "scaler": scaler,
        "y_scaler": y_scaler,
        "lookback_days": lookback,
        "horizon_days": horizon,
        "resample_freq": RESAMPLE_FREQ
    }
    meta_path = os.path.join(MODELS_DIR, "bod_model.pkl")
    joblib.dump(meta, meta_path)
    print("Saved metadata to:", meta_path)

    # Quick plot of train history (loss)
    try:
        hist = results['history'].history
        plt.figure(figsize=(8,4))
        plt.plot(hist['loss'], label='train_loss')
        plt.plot(hist['val_loss'], label='val_loss')
        plt.title("Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(MODELS_DIR, "training_loss.png"), dpi=200)
        print("Saved training loss plot.")
    except Exception:
        pass

    # Evaluate final predictions on test set and print some examples (inverse transform y)
    preds_scaled = results['preds_test']
    y_test_scaled = results['y_test']
    # Inverse transform
    preds = y_scaler.inverse_transform(preds_scaled.reshape(-1,1)).flatten()
    y_test_original = y_scaler.inverse_transform(y_test_scaled.reshape(-1,1)).flatten()
    for i in range(min(8, len(preds))):
        print(f"Test sample {i}: actual BOD@+{horizon}d = {y_test_original[i]:.3f}, pred = {preds[i]:.3f}")

    # Print final metrics
    final_r2 = results['r2_test']
    final_rmse = results['rmse_test']
    print(f"\nFinal test R2: {final_r2:.4f}, RMSE: {final_rmse:.4f}")
    print("Done.")

if __name__ == "__main__":
    main()

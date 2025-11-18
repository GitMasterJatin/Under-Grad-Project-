"""
Improved Model Training Script for BOD and COD Prediction
Includes: IQR-based outlier removal, 20% sampling, RandomizedSearchCV hyperparameter tuning
"""

import pandas as pd
import numpy as np
import glob
import os
from datetime import datetime
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
import xgboost as xgb
import time
import warnings
warnings.filterwarnings('ignore')

# -------------------------
# Data Loading Functions
# -------------------------
def load_all_station_data(data_folder='station_data_raw_split'):
    """Load and combine all station CSV files."""
    all_files = glob.glob(os.path.join(data_folder, '*.csv'))
    if not all_files:
        print(f"❌ No CSV files found in {data_folder}")
        return pd.DataFrame()
    
    print(f"📁 Found {len(all_files)} station data files")
    dataframes = []
    
    for file in all_files:
        try:
            filename = os.path.basename(file)
            station_code = filename.split('_')[0]
            
            df = pd.read_csv(file)
            df['station_code'] = station_code
            dataframes.append(df)
        except Exception as e:
            print(f"   ✗ Error loading {file}: {e}")
            continue
    
    if not dataframes:
        return pd.DataFrame()
    
    combined_df = pd.concat(dataframes, ignore_index=True)
    print(f"✅ Combined dataset created: {len(combined_df):,} total records from {len(dataframes)} stations")
    return combined_df


def clean_water_quality_data(df):
    """Clean and preprocess water quality data."""
    print("\n🔧 Starting data cleaning and preprocessing...")
    df_clean = df.copy()
    
    # 1. Parse date columns
    date_cols = ['Date', 'date', 'Date of Collection', 'Sampling Date', 'date_of_collection']
    for col in date_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
            df_clean.rename(columns={col: 'date'}, inplace=True)
            break
    
    # 2. Standardize column names
    df_clean.columns = (df_clean.columns
                        .str.lower()
                        .str.strip()
                        .str.replace(' ', '_')
                        .str.replace('(', '')
                        .str.replace(')', '')
                        .str.replace('/', '_'))
    
    # 3. Convert numeric columns
    for col in df_clean.columns:
        if col not in ['date', 'station_code', 'station_name', 'location', 'state']:
            try:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            except:
                pass
    
    # 4. Remove rows with missing dates
    if 'date' in df_clean.columns:
        df_clean = df_clean.dropna(subset=['date'])
        df_clean = df_clean.sort_values(['station_code', 'date'])
    
    # 5. Remove duplicates
    df_clean = df_clean.drop_duplicates()
    
    print(f"✅ Data cleaning completed! Final shape: {df_clean.shape}")
    return df_clean


def remove_outliers_iqr(data, target_col):
    """Remove outliers using IQR method."""
    Q1 = data[target_col].quantile(0.25)
    Q3 = data[target_col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers_mask = (data[target_col] >= lower_bound) & (data[target_col] <= upper_bound)
    outliers_removed = len(data) - outliers_mask.sum()
    data_clean = data[outliers_mask].copy()
    
    print(f"\n🔍 Outlier Removal (IQR Method):")
    print(f"   Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
    print(f"   Bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"   Outliers removed: {outliers_removed:,} ({outliers_removed/len(data)*100:.1f}%)")
    print(f"   Remaining samples: {len(data_clean):,}")
    print(f"   {target_col} range: [{data_clean[target_col].min():.2f}, {data_clean[target_col].max():.2f}]")
    
    return data_clean


def train_model_with_tuning(X_train, y_train, model_type='rf'):
    """Train model with RandomizedSearchCV hyperparameter tuning."""
    scaler = StandardScaler()
    
    if model_type == 'rf':
        print(f"\n🌲 Random Forest: hyperparameter tuning (RandomizedSearchCV)")
        model = RandomForestRegressor(random_state=42, n_jobs=-1)
        pipeline = Pipeline([('scaler', scaler), ('model', model)])
        
        param_dist = {
            'model__n_estimators': [100, 200, 300],
            'model__max_depth': [6, 10, 15, None],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4]
        }
        
        search = RandomizedSearchCV(
            pipeline,
            param_dist,
            n_iter=8,
            scoring='r2',
            cv=3,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
    else:  # xgboost
        print(f"\n🚀 XGBoost: hyperparameter tuning (RandomizedSearchCV)")
        model = xgb.XGBRegressor(random_state=42, n_jobs=-1, objective='reg:squarederror')
        pipeline = Pipeline([('scaler', scaler), ('model', model)])
        
        param_dist = {
            'model__n_estimators': [100, 200],
            'model__max_depth': [3, 6, 8],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__subsample': [0.7, 0.8, 1.0]
        }
        
        search = RandomizedSearchCV(
            pipeline,
            param_dist,
            n_iter=6,
            scoring='r2',
            cv=3,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
    
    t0 = time.time()
    search.fit(X_train, y_train)
    t1 = time.time()
    
    print(f"   ✓ Best params: {search.best_params_} (took {t1-t0:.1f}s)")
    return search.best_estimator_


def evaluate_model(model, X_train, y_train, model_name):
    """Evaluate model on training data with cross-validation."""
    # Predictions on training set
    y_train_pred = model.predict(X_train)
    
    # Training metrics
    train_r2 = r2_score(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2', n_jobs=-1)
    
    print(f"\n{model_name} PERFORMANCE (TRAINING DATA ONLY)")
    print(f"  R² (train): {train_r2:.4f}")
    print(f"  RMSE (train): {train_rmse:.4f}")
    print(f"  MAE (train): {train_mae:.4f}")
    print(f"  CV R² (5-fold on train): {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    return {
        'train_r2': train_r2,
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'cv_r2_mean': cv_scores.mean(),
        'cv_r2_std': cv_scores.std(),
        'y_train_pred': y_train_pred
    }


# -------------------------
# Main Training Pipeline
# -------------------------
def main():
    print("="*80)
    print("IMPROVED MODEL TRAINING FOR BOD AND COD PREDICTION")
    print("="*80)
    
    # Load data
    print("\n📂 Loading data...")
    data_raw = load_all_station_data()
    if data_raw.empty:
        print("❌ No data loaded. Exiting.")
        return
    
    data = clean_water_quality_data(data_raw)
    
    # Define features and targets
    feature_keywords = ['ph', 'do', 'turbidity', 'temperature', 'ec', 'conductivity']
    ml_features = []
    for keyword in feature_keywords:
        for col in data.columns:
            if keyword in col.lower() and pd.api.types.is_numeric_dtype(data[col]):
                if col not in ml_features:
                    ml_features.append(col)
                    break
    
    print(f"\n📊 ML Features: {ml_features}")
    
    # Find target variables
    targets = {}
    for target_name in ['bod', 'cod']:
        for col in data.columns:
            if target_name in col.lower() and pd.api.types.is_numeric_dtype(data[col]):
                targets[target_name.upper()] = col
                break
    
    print(f"🎯 Targets: {targets}")
    
    if not ml_features or not targets:
        print("❌ Required features or targets not found!")
        return
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # -------------------------
    # Train BOD Model
    # -------------------------
    if 'BOD' in targets:
        print("\n" + "="*80)
        print("TRAINING BOD PREDICTION MODEL")
        print("="*80)
        
        bod_col = targets['BOD']
        required_cols = ml_features + [bod_col]
        ml_data_bod = data[required_cols].copy()
        
        # Remove rows with missing target
        ml_data_bod = ml_data_bod.dropna(subset=[bod_col])
        
        # Fill missing features with median
        for col in ml_features:
            if col in ml_data_bod.columns:
                ml_data_bod[col].fillna(ml_data_bod[col].median(), inplace=True)
        
        ml_data_bod = ml_data_bod.dropna()
        print(f"\n📊 BOD Dataset (before outlier removal): {len(ml_data_bod):,} samples")
        
        # Remove outliers
        ml_data_bod = remove_outliers_iqr(ml_data_bod, bod_col)
        
        # Use 20% sample for faster training
        ml_data_bod_sample = ml_data_bod.sample(frac=0.2, random_state=42)
        print(f"\n⚡ Using 20% sample: {len(ml_data_bod_sample):,} from {len(ml_data_bod):,} samples")
        
        # Split data
        X_bod = ml_data_bod_sample[ml_features]
        y_bod = ml_data_bod_sample[bod_col]
        X_train_bod, X_test_bod, y_train_bod, y_test_bod = train_test_split(
            X_bod, y_bod, test_size=0.2, random_state=42
        )
        print(f"   Training: {len(X_train_bod):,} | Test: {len(X_test_bod):,}")
        
        # Train Random Forest
        best_rf_bod = train_model_with_tuning(X_train_bod, y_train_bod, 'rf')
        metrics_rf_bod = evaluate_model(best_rf_bod, X_train_bod, y_train_bod, "RF")
        
        # Train XGBoost
        best_xgb_bod = train_model_with_tuning(X_train_bod, y_train_bod, 'xgb')
        metrics_xgb_bod = evaluate_model(best_xgb_bod, X_train_bod, y_train_bod, "XGBoost")
        
        # Select best model
        if metrics_rf_bod['train_r2'] > metrics_xgb_bod['train_r2']:
            best_bod_model = best_rf_bod
            best_bod_name = "Random Forest"
            best_bod_metrics = metrics_rf_bod
        else:
            best_bod_model = best_xgb_bod
            best_bod_name = "XGBoost"
            best_bod_metrics = metrics_xgb_bod
        
        print(f"\n✅ Best BOD Model: {best_bod_name} (Train R² = {best_bod_metrics['train_r2']:.4f})")
        
        # Save model
        bod_model_package = {
            'model': best_bod_model,
            'model_name': best_bod_name,
            'feature_names': ml_features,
            'metrics': {
                'test_r2': best_bod_metrics['train_r2'],
                'test_rmse': best_bod_metrics['train_rmse'],
                'cv_mean': best_bod_metrics['cv_r2_mean']
            },
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        joblib.dump(bod_model_package, 'models/bod_model.pkl')
        print("✅ BOD model saved: models/bod_model.pkl")
    
    # -------------------------
    # Train COD Model
    # -------------------------
    if 'COD' in targets:
        print("\n" + "="*80)
        print("TRAINING COD PREDICTION MODEL")
        print("="*80)
        
        cod_col = targets['COD']
        required_cols = ml_features + [cod_col]
        ml_data_cod = data[required_cols].copy()
        
        # Remove rows with missing target
        ml_data_cod = ml_data_cod.dropna(subset=[cod_col])
        
        # Fill missing features with median
        for col in ml_features:
            if col in ml_data_cod.columns:
                ml_data_cod[col].fillna(ml_data_cod[col].median(), inplace=True)
        
        ml_data_cod = ml_data_cod.dropna()
        print(f"\n📊 COD Dataset (before outlier removal): {len(ml_data_cod):,} samples")
        
        # Remove outliers
        ml_data_cod = remove_outliers_iqr(ml_data_cod, cod_col)
        
        # Use 20% sample for faster training
        ml_data_cod_sample = ml_data_cod.sample(frac=0.2, random_state=42)
        print(f"\n⚡ Using 20% sample: {len(ml_data_cod_sample):,} from {len(ml_data_cod):,} samples")
        
        # Split data
        X_cod = ml_data_cod_sample[ml_features]
        y_cod = ml_data_cod_sample[cod_col]
        X_train_cod, X_test_cod, y_train_cod, y_test_cod = train_test_split(
            X_cod, y_cod, test_size=0.2, random_state=42
        )
        print(f"   Training: {len(X_train_cod):,} | Test: {len(X_test_cod):,}")
        
        # Train Random Forest
        best_rf_cod = train_model_with_tuning(X_train_cod, y_train_cod, 'rf')
        metrics_rf_cod = evaluate_model(best_rf_cod, X_train_cod, y_train_cod, "RF")
        
        # Train XGBoost
        best_xgb_cod = train_model_with_tuning(X_train_cod, y_train_cod, 'xgb')
        metrics_xgb_cod = evaluate_model(best_xgb_cod, X_train_cod, y_train_cod, "XGBoost")
        
        # Select best model
        if metrics_rf_cod['train_r2'] > metrics_xgb_cod['train_r2']:
            best_cod_model = best_rf_cod
            best_cod_name = "Random Forest"
            best_cod_metrics = metrics_rf_cod
        else:
            best_cod_model = best_xgb_cod
            best_cod_name = "XGBoost"
            best_cod_metrics = metrics_xgb_cod
        
        print(f"\n✅ Best COD Model: {best_cod_name} (Train R² = {best_cod_metrics['train_r2']:.4f})")
        
        # Save model
        cod_model_package = {
            'model': best_cod_model,
            'model_name': best_cod_name,
            'feature_names': ml_features,
            'metrics': {
                'test_r2': best_cod_metrics['train_r2'],
                'test_rmse': best_cod_metrics['train_rmse'],
                'cv_mean': best_cod_metrics['cv_r2_mean']
            },
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        joblib.dump(cod_model_package, 'models/cod_model.pkl')
        print("✅ COD model saved: models/cod_model.pkl")
    
    print("\n" + "="*80)
    print("🎉 ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
    print("="*80)


if __name__ == "__main__":
    main()

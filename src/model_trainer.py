import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report
import joblib

def load_data(filepath: str) -> pd.DataFrame:
    """
    loads the flight dataset from a specified csv file.

    parameters:
        filepath (str): the path to the csv file containing flight data.

    returns:
        pd.DataFrame: the loaded dataframe.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"data file not found at {filepath}. run data_generator.py first.")
    return pd.read_csv(filepath)

def preprocess_and_engineer_features(df: pd.DataFrame) -> tuple:
    """
    preprocesses the dataset by defining features and targets, and scales the numerical features.

    parameters:
        df (pd.DataFrame): the raw flight dataframe.

    returns:
        tuple: contains the scaled feature array, path efficiency target, conflict target, and the fitted scaler.
    """
    feature_cols = [
        "distance_nm", "weather_severity", "traffic_density", "altitude_ft", "speed_kts"
    ]
    
    x = df[feature_cols]
    y_efficiency = df["path_efficiency"]
    y_conflict = df["conflict_detected"]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    return x_scaled, y_efficiency, y_conflict, scaler

def train_efficiency_model(x_train, y_train, x_test, y_test) -> RandomForestRegressor:
    """
    trains a random forest regressor to predict path efficiency.

    parameters:
        x_train: training features.
        y_train: training targets.
        x_test: testing features.
        y_test: testing targets.

    returns:
        RandomForestRegressor: the trained regression model.
    """
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    
    predictions = model.predict(x_test)
    mse = mean_squared_error(y_test, predictions)
    #print metrics
    print(f"path efficiency model (random forest) mse: {mse:.4f}")
    
    return model

def train_conflict_model(x_train, y_train, x_test, y_test) -> XGBClassifier:
    """
    trains an xgboost classifier to detect potential airspace conflicts.

    parameters:
        x_train: training features.
        y_train: training targets.
        x_test: testing features.
        y_test: testing targets.

    returns:
        XGBClassifier: the trained classification model.
    """
    model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    model.fit(x_train, y_train)
    
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"conflict detection model (xgboost) accuracy: {accuracy:.4f}")
    print("classification report:\n", classification_report(y_test, predictions))
    
    return model

def train_anomaly_detector(x_data) -> IsolationForest:
    """
    trains an isolation forest model to detect anomalous route deviations and conditions.

    parameters:
        x_data: the full scaled feature dataset.

    returns:
        IsolationForest: the trained anomaly detection model.
    """
    model = IsolationForest(contamination=0.05, random_state=42)
    model.fit(x_data)
    print("anomaly detection model (isolation forest) trained successfully.")
    
    return model

def save_models(models: dict, output_dir: str = "models") -> None:
    """
    serializes and saves the trained models and preprocessing artifacts to disk.

    parameters:
        models (dict): a dictionary mapping model names to their respective trained objects.
        output_dir (str): the directory where models should be saved.
    """
    os.makedirs(output_dir, exist_ok=True)
    for name, model in models.items():
        filepath = os.path.join(output_dir, f"{name}.joblib")
        joblib.dump(model, filepath)
        print(f"saved {name} to {filepath}")

if __name__ == "__main__":
    data_path = os.path.join("data", "flight_data.csv")
    df = load_data(data_path)
    
    x_scaled, y_eff, y_conf, scaler = preprocess_and_engineer_features(df)
    
    #split data for supervised models
    x_train_e, x_test_e, y_train_e, y_test_e = train_test_split(x_scaled, y_eff, test_size=0.2, random_state=42)
    x_train_c, x_test_c, y_train_c, y_test_c = train_test_split(x_scaled, y_conf, test_size=0.2, random_state=42)
    
    print("training path efficiency predictor...")
    eff_model = train_efficiency_model(x_train_e, y_train_e, x_test_e, y_test_e)
    
    print("\ntraining conflict detection classifier...")
    conf_model = train_conflict_model(x_train_c, y_train_c, x_test_c, y_test_c)
    
    print("\ntraining anomaly detector...")
    anomaly_model = train_anomaly_detector(x_scaled)
    
    models_to_save = {
        "scaler": scaler,
        "efficiency_model": eff_model,
        "conflict_model": conf_model,
        "anomaly_model": anomaly_model
    }
    
    save_models(models_to_save)

# models.py
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from joblib import dump, load


class EVModels:
    def __init__(self):   # ✅ fixed constructor
        # Encoders and scalers
        self.le_city = LabelEncoder()
        self.le_state = LabelEncoder()
        self.scaler_state = StandardScaler()
        self.scaler_city = StandardScaler()
        # Models
        self.state_model = RandomForestClassifier(n_estimators=200, random_state=42)
        self.city_model = RandomForestClassifier(n_estimators=200, random_state=42)
        # Metadata
        self.city_classes_ = None
        self.state_classes_ = None

    def load_data(self, excel_path: Union[str, Path]) -> pd.DataFrame:
        df = pd.read_excel(excel_path)
        # Basic cleaning
        df = df.dropna(subset=['Latitude', 'Longitude', 'City', 'State'])
        return df

    def fit(self, df: pd.DataFrame):
        # Encode
        df_enc = df.copy()
        df_enc['City'] = self.le_city.fit_transform(df_enc['City'])
        df_enc['State'] = self.le_state.fit_transform(df_enc['State'])
        self.city_classes_ = list(self.le_city.classes_)
        self.state_classes_ = list(self.le_state.classes_)

        # State model: X=[lat, lon, city] -> y=state
        X_state = df_enc[['Latitude', 'Longitude', 'City']]
        y_state = df_enc['State']
        Xs_train, Xs_test, ys_train, ys_test = train_test_split(
            X_state, y_state, test_size=0.2, random_state=42, stratify=y_state
        )
        Xs_train = self.scaler_state.fit_transform(Xs_train)
        Xs_test = self.scaler_state.transform(Xs_test)
        self.state_model.fit(Xs_train, ys_train)
        ys_pred = self.state_model.predict(Xs_test)
        acc_state = float(accuracy_score(ys_test, ys_pred))

        # City model: filter very rare cities (frequency > 1)
        city_counts = df_enc['City'].value_counts()
        df_city = df_enc[df_enc['City'].isin(city_counts[city_counts > 1].index)].copy()
        X_city = df_city[['Latitude', 'Longitude', 'State']]
        y_city = df_city['City']
        Xc_train, Xc_test, yc_train, yc_test = train_test_split(
            X_city, y_city, test_size=0.2, random_state=42, stratify=y_city
        )
        Xc_train = self.scaler_city.fit_transform(Xc_train)
        Xc_test = self.scaler_city.transform(Xc_test)
        self.city_model.fit(Xc_train, yc_train)
        yc_pred = self.city_model.predict(Xc_test)
        acc_city = float(accuracy_score(yc_test, yc_pred))

        return {"state_acc": acc_state, "city_acc": acc_city}

    def predict_state(self, lat: float, lon: float, city_name: str) -> str:
        # Validate city
        if self.city_classes_ is None or city_name not in self.city_classes_:
            return f"City '{city_name}' not in training data"
        city_enc = self.le_city.transform([city_name])[0]
        sample = pd.DataFrame([[lat, lon, city_enc]], columns=['Latitude', 'Longitude', 'City'])
        sample_scaled = self.scaler_state.transform(sample)
        pred = self.state_model.predict(sample_scaled)
        return self.le_state.inverse_transform(pred)[0]   # ✅ return string

    def predict_city(self, lat: float, lon: float, state_name: str) -> str:
        # Validate state
        if self.state_classes_ is None or state_name not in self.state_classes_:
            return f"State '{state_name}' not in training data"
        state_enc = self.le_state.transform([state_name])[0]
        sample = pd.DataFrame([[lat, lon, state_enc]], columns=['Latitude', 'Longitude', 'State'])
        sample_scaled = self.scaler_city.transform(sample)
        pred = self.city_model.predict(sample_scaled)
        return self.le_city.inverse_transform(pred)[0]   # ✅ return string

    def save(self, folder: Union[str, Path] = "artifacts"):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        dump(self.state_model, folder / "state_model.joblib")
        dump(self.city_model, folder / "city_model.joblib")
        dump(self.le_city, folder / "le_city.joblib")
        dump(self.le_state, folder / "le_state.joblib")
        dump(self.scaler_state, folder / "scaler_state.joblib")
        dump(self.scaler_city, folder / "scaler_city.joblib")
        dump(self.city_classes_, folder / "city_classes.joblib")
        dump(self.state_classes_, folder / "state_classes.joblib")

    def load(self, folder: Union[str, Path] = "artifacts"):
        folder = Path(folder)
        self.state_model = load(folder / "state_model.joblib")
        self.city_model = load(folder / "city_model.joblib")
        self.le_city = load(folder / "le_city.joblib")
        self.le_state = load(folder / "le_state.joblib")
        self.scaler_state = load(folder / "scaler_state.joblib")
        self.scaler_city = load(folder / "scaler_city.joblib")
        self.city_classes_ = load(folder / "city_classes.joblib")
        self.state_classes_ = load(folder / "state_classes.joblib")


def train_and_save(excel_path: Union[str, Path], artifacts_dir: Union[str, Path] = "artifacts"):
    ev = EVModels()
    df = ev.load_data(excel_path)
    metrics = ev.fit(df)
    ev.save(artifacts_dir)
    return metrics

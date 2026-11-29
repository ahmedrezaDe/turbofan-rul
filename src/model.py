"""Random Forest model for predicting remaining useful life (RUL) on C-MAPSS FD001.

This mirrors the final model selected in notebooks/02_modelling.ipynb.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Near-constant in FD001 (see notebooks/01_explore_data.ipynb)
DROP = ["op_1", "op_2", "op_3", "s_1", "s_5", "s_6", "s_10", "s_16", "s_18", "s_19"]
SENSORS = [f"s_{i}" for i in range(1, 22) if f"s_{i}" not in DROP]

# Above this, an engine shows no measurable degradation
MAX_RUL = 125


def train_model(train: pd.DataFrame) -> RandomForestRegressor:
    """Fit the Random Forest on all training engines, using the capped RUL as target."""
    model = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
    )
    model.fit(train[SENSORS], train["RUL"].clip(upper=MAX_RUL))
    return model


def predict_rul(model: RandomForestRegressor, rows: pd.DataFrame) -> np.ndarray:
    """Predict RUL (in cycles) for each row of sensor readings."""
    return model.predict(rows[SENSORS])


def true_rul_per_cycle(engine: pd.DataFrame, rul_at_last_cycle: float) -> pd.Series:
    """Ground-truth RUL at every recorded cycle of a test engine, capped like the target."""
    last_cycle = engine["cycle"].max()
    return (rul_at_last_cycle + last_cycle - engine["cycle"]).clip(upper=MAX_RUL)

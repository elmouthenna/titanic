import pandas as pd
from typing import List


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess a Titanic dataframe and return selected features.

    This function is defensive: it checks required columns, fills missing
    values safely, and maps categorical values to integers with sensible
    defaults.
    """
    df = df.copy()

    required: List[str] = [
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for preprocessing: {missing}")

    # Encode Sex (safe mapping, keep nullable integer dtype)
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df["Sex"] = df["Sex"].fillna(-1).astype("Int64")

    # Fill missing Age with median if available, otherwise 0
    if df["Age"].notna().any():
        age_median = df["Age"].median()
    else:
        age_median = 0
    df["Age"] = df["Age"].fillna(age_median)

    # Embarked: mode may be empty if column all-NaN
    mode_embarked = df["Embarked"].mode()
    if mode_embarked.empty:
        fill_emb = "S"
    else:
        fill_emb = mode_embarked[0]
    df["Embarked"] = df["Embarked"].fillna(fill_emb)
    df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})
    df["Embarked"] = df["Embarked"].fillna(0).astype("Int64")

    # Fill Fare (test.csv can have NaN)
    if "Fare" in df.columns:
        if df["Fare"].notna().any():
            fare_median = df["Fare"].median()
        else:
            fare_median = 0
        df["Fare"] = df["Fare"].fillna(fare_median)

    features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    return df[features]

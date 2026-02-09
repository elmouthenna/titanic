import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from src.load_data import load_train
from src.preprocess import preprocess


MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_FILE = MODEL_DIR / "rf_model.joblib"


def train(save: bool = True, random_state: int = 42):
    """Train a RandomForest on the training data and optionally save it.

    Returns the trained classifier.
    """
    df = load_train()
    if "Survived" not in df.columns:
        raise ValueError("Training data must contain 'Survived' column")

    X = preprocess(df)
    y = df["Survived"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"Validation accuracy: {acc:.4f}")
    print(classification_report(y_val, y_pred))

    if save:
        joblib.dump(clf, MODEL_FILE)
        print(f"Model saved to {MODEL_FILE}")

    return clf


if __name__ == "__main__":
    train()

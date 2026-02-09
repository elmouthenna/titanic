import joblib
from pathlib import Path
import pandas as pd

from src.load_data import load_test
from src.preprocess import preprocess


MODEL_FILE = (
    Path(__file__).resolve().parent.parent / "models" / "rf_model.joblib"
)


def predict_and_save(output_path: Path | None = None):
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_FILE}. Train the model first."
        )
    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent / "submission.csv"

    clf = joblib.load(MODEL_FILE)
    df_test = load_test()
    if "PassengerId" not in df_test.columns:
        raise ValueError("Test data must contain 'PassengerId' column")

    passenger_ids = df_test["PassengerId"]
    X_test = preprocess(df_test)
    preds = clf.predict(X_test)

    submission = pd.DataFrame(
        {"PassengerId": passenger_ids, "Survived": preds}
    )
    submission.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")
    return submission


if __name__ == "__main__":
    predict_and_save()

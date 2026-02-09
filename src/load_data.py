import pandas as pd
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parent.parent / "data"


def load_train():
    return pd.read_csv(DATA_PATH / "train.csv")


def load_test():
    return pd.read_csv(DATA_PATH / "test.csv")

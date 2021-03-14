#!/usr/bin/env python3
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from churn.model import build_pipeline, NUMERIC, CATEGORICAL

def main():
    df = pd.read_csv(ROOT / "data/samples/customers.csv")
    X = df[NUMERIC + CATEGORICAL]
    y = df["churned"]
    pipe = build_pipeline().fit(X, y)
    print("score", pipe.score(X, y))
    print(pipe.predict(X.head(3)))

if __name__ == "__main__":
    main()

import sys

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from train import FEATURES, MODEL_PATH

MIN_R2 = 0.84 #is the lowest score we accept. It is just above our baseline of 0.837, so a new model must beat the baseline.


def main():
    data = fetch_california_housing(as_frame=True)
    _, X_test, _, y_test = train_test_split(                                  #keeps only the test data, because nothing is trained here.
        data.data[FEATURES], data.target, test_size=0.2, random_state=42
    )

    model = joblib.load(MODEL_PATH)
    r2 = r2_score(y_test, model.predict(X_test))
    print(f"R2 score: {r2:.3f} (minimum {MIN_R2})")

    if r2 < MIN_R2:
        sys.exit("Model is not good enough. Stopping.")         #prints the message and ends with an error code. GitHub Actions sees that code and stops
    print("Model passed the quality check")


if __name__ == "__main__":
    main()
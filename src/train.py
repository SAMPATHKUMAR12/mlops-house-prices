from pathlib import Path                                      #Handles file paths the same way on Windows and Linux

import joblib                                                 #Saves the model to a file
from sklearn.datasets import fetch_california_housing         #Downloads the housing dataset
from sklearn.ensemble import HistGradientBoostingRegressor    #The model. A regressor predicts a number, here a price
from sklearn.metrics import mean_absolute_error, r2_score     #Two ways to measure how good the model is
from sklearn.model_selection import train_test_split          #Splits the data into a training part and a testing part

MODEL_PATH = Path("models/model.joblib")                      #where the model will be saved.
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveOccup", "Latitude", "Longitude"]     #the columns the model learns from


def main():
    # 1. Load the data
    data = fetch_california_housing(as_frame=True)       #downloads the data. as_frame=True returns it as a pandas table with column names.
    X = data.data[FEATURES]                              #keeps only our six columns. X is the input.
    y = data.target                                      #is the answer the model should learn: the median house value in that area.

    # 2. Keep 20% aside to test the model on data it has never seen
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42                 #makes the random split identical on every run, so you can compare results fairly. The number itself has no special meaning.
    )

    # 3. Train
    model = HistGradientBoostingRegressor(random_state=42)           #creates an untrained model. It builds many small decision trees, each one correcting the mistakes of the trees before it.
    model.fit(X_train, y_train)                                    #is where the learning happens. The model finds patterns that link the inputs to the prices.

    # 4. Evaluate (the target is in units of $100,000)
    predictions = model.predict(X_test)                                                  #predicts prices for the unseen 20%.
    print(f"Average error: ${mean_absolute_error(y_test, predictions) * 100_000:,.0f}")   #is how far off the predictions are on average
    print(f"R2 score: {r2_score(y_test, predictions):.3f}")                       #gives an overall score: 1.0 is perfect, and 0 is no better than always guessing the average.

    # 5. Save
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
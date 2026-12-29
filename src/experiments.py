import mlflow
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from train import FEATURES                    # reuses the column list from train.py, so both scripts always use the same columns.

EXPERIMENTS = {                               #lists the four versions. Each has a name and three settings
    "baseline": {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31},        #learning_rate: how big a correction each new tree makes. Smaller is more careful but needs more trees.
    "more-trees": {"learning_rate": 0.1, "max_iter": 500, "max_leaf_nodes": 31},       #max_iter: how many trees to build.
    "slow-learner": {"learning_rate": 0.05, "max_iter": 500, "max_leaf_nodes": 31},     #max_leaf_nodes: how detailed each tree can be.
    "bigger-trees": {"learning_rate": 0.05, "max_iter": 500, "max_leaf_nodes": 63},      #baseline uses scikit-learn's default settings, so it is the same model we already trained.
}


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")            #saves everything to a small database file in our project folder.
    mlflow.set_experiment("house-prices")                     #creates a named group for our runs, or reuses it if it exists.

    data = fetch_california_housing(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data[FEATURES], data.target, test_size=0.2, random_state=42
    )

    for name, params in EXPERIMENTS.items():                              #repeats the block below once for each version
        with mlflow.start_run(run_name=name):                           #starts a run, which is one recorded training attempt. It closes by itself when the block ends.
            model = HistGradientBoostingRegressor(random_state=42, **params)          #**params passes the three settings to the model.
            model.fit(X_train, y_train)

            predictions = model.predict(X_test)
            error = mean_absolute_error(y_test, predictions) * 100_000
            r2 = r2_score(y_test, predictions)

            mlflow.log_params(params)                                         #records the settings we chose
            mlflow.log_metric("average_error_usd", error)                      #mlflow.log_metric(...) records a score.
            mlflow.log_metric("r2", r2)
            print(f"{name}: average error ${error:,.0f}, R2 {r2:.3f}")


if __name__ == "__main__":
    main()
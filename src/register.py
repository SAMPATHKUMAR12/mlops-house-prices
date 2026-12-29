import joblib
import mlflow
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from train import FEATURES, MODEL_PATH

MODEL_NAME = "house-price-model"                   # is the model's name in the registry
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]     #names a scikit-learn class that this model uses inside. MLflow blocks it by default, because a model file from a stranger could be harmful. We trained this one ourself, so it is safe to allow.


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    # 1. Find the run with the highest R2 score
    best = mlflow.search_runs(                                         #searches our recorded runs
        experiment_names=["house-prices"],
        order_by=["metrics.r2 DESC"],               #puts the highest R2 first, and max_results=1 keeps only that one
        max_results=1,
        output_format="list",                        #returns a list of runs, and [0] takes the first
    )[0]
    print(f"Best run: {best.info.run_name}, R2 {best.data.metrics['r2']:.3f}")



    # 2. Train that version again with the same data and settings
    data = fetch_california_housing(as_frame=True)
    X_train, _, y_train, _ = train_test_split(
        data.data[FEATURES], data.target, test_size=0.2, random_state=42
    )
    model = HistGradientBoostingRegressor(
        random_state=42,
        learning_rate=float(best.data.params["learning_rate"]),
        max_iter=int(best.data.params["max_iter"]),
        max_leaf_nodes=int(best.data.params["max_leaf_nodes"]),
    )
    model.fit(X_train, y_train)          #before we recorded only settings and scores, not the models. The same data, settings and random_state recreate the same model




    # 3. Save it in the registry and mark it as the champion
    with mlflow.start_run(run_id=best.info.run_id):               # reopens the winning run, so the model is attached to its own scores
        info = mlflow.sklearn.log_model(                      #log_model(...) saves the model. registered_model_name also adds it to the registry as a new version
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            skops_trusted_types=TRUSTED_TYPES,
        )
    version = info.registered_model_version
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)         #set_registered_model_alias(..., "champion", version) puts the label champion on this version. When a better model comes along, you move the label
    print(f"Registered {MODEL_NAME} version {version} as champion")




    # 4. Load the champion back and save it where the API looks for it
    champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")       #load_model("models:/...@champion") loads whichever version has the champion label
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(champion, MODEL_PATH)                      #joblib.dump(...) replaces models/model.joblib, so your API uses the better model with no code changes
    print(f"Champion saved to {MODEL_PATH}")





if __name__ == "__main__":
    main()
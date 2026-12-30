from pathlib import Path

from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from train import FEATURES

REPORTS = Path("reports")


def check_drift(name, reference, current):
    # Compare the two tables and save a report you can open in a browser
    report = Report([DataDriftPreset()])                                               #DataDriftPreset() is a ready-made set of drift checks. Evidently picks a suitable test for each column
    result = report.run(current_data=current, reference_data=reference)              #compares new data (current) with training data (reference)
    path = REPORTS / f"{name}.html"                                       #builds the path, such as reports/normal.html
    result.save_html(str(path))                                    #writes a report with charts

    # Print a short summary
    print(f"\n{name}:")
    for metric in result.dict()["metrics"]:                     #result.dict()["metrics"] gives the same results as plain data, so a script can use them
        config = metric["config"]
        if "column" in config:                         # if "column" in config skips the overall summary and keeps the per-column results
            score = metric["value"]
            status = "DRIFT" if score >= config["threshold"] else "ok"          #config["threshold"] is Evidently's own limit, 0.1 here. A score at or above it means drift.
            print(f"  {config['column']:<10} {score:.3f}  {status}")
    print(f"  Report saved to {path}")


def main():
    REPORTS.mkdir(exist_ok=True)

    # 1. The data the model learned from, and data it has not seen
    data = fetch_california_housing(as_frame=True)
    X_train, X_test = train_test_split(
        data.data[FEATURES], test_size=0.2, random_state=42
    )

    # 2. Pretend the world changed: incomes rose 30%, houses got 10 years older
    changed = X_test.copy()
    changed["MedInc"] = changed["MedInc"] * 1.3
    changed["HouseAge"] = changed["HouseAge"] + 10

    # 3. Check both
    check_drift("normal", X_train, X_test)
    check_drift("changed", X_train, changed)


if __name__ == "__main__":
    main()
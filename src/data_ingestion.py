from pathlib import Path
import pandas as pd
import yaml


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    raw_path = Path(params["data"]["path"])
    output_path = Path("data/ingested/telecom_churn.csv")
    target = params["data"]["target_column"]
    id_column = params["data"]["id_column"]
    feature_columns = (
        params["preprocessing"]["numerical_columns"]
        + params["preprocessing"]["nominal_columns"]
        + params["preprocessing"]["ordinal_columns"]
    )
    required_columns = feature_columns + [target]

    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found: {raw_path}")

    data = pd.read_csv(raw_path)
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if id_column in data.columns:
        data = data.drop(columns=[id_column])

    data = data[required_columns].copy()

    if data.empty:
        raise ValueError("The input dataset is empty.")
    if data[target].isna().any():
        raise ValueError(f"Target column '{target}' contains missing values.")

    data[target] = pd.to_numeric(data[target], errors="raise").astype(int)
    if not set(data[target].unique()).issubset({0, 1}):
        raise ValueError(f"'{target}' must contain binary labels 0 and 1.")

    for column in params["preprocessing"]["numerical_columns"]:
        data[column] = pd.to_numeric(data[column], errors="raise")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()

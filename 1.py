from pathlib import Path

import pandas as pd


data_file = Path(__file__).parent / "data" / "titanic.csv"


def load_data():
    return pd.read_csv(data_file)


def handle_missing(data):
    deleted_data = data.dropna(subset=["Age", "Embarked"]).copy()

    filled_data = data.copy()
    filled_data["Age"] = filled_data["Age"].fillna(filled_data["Age"].median())
    filled_data["Cabin"] = filled_data["Cabin"].fillna("Unknown")
    filled_data["Embarked"] = filled_data["Embarked"].fillna(
        filled_data["Embarked"].mode()[0]
    )

    interpolated_data = data.copy()
    interpolated_data["Age"] = interpolated_data["Age"].interpolate(
        limit_direction="both"
    )
    interpolated_data["Cabin"] = interpolated_data["Cabin"].fillna("Unknown")
    interpolated_data["Embarked"] = interpolated_data["Embarked"].fillna(
        interpolated_data["Embarked"].mode()[0]
    )

    return deleted_data, filled_data, interpolated_data


def remove_duplicates(data):
    return data.drop_duplicates()


def standardize_data(data):
    return data.copy()


def handle_outliers(data):
    return data.copy()


def main():
    data = load_data()
    print("数据行列数：", data.shape)
    print("\n各列缺失值数量：")
    print(data.isnull().sum())

    deleted_data, filled_data, interpolated_data = handle_missing(data)
    print("\n删除缺失值后行数：", len(deleted_data))
    print("填充后缺失值总数：", filled_data.isnull().sum().sum())
    print("插值后缺失值总数：", interpolated_data.isnull().sum().sum())


if __name__ == "__main__":
    main()

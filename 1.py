from pathlib import Path

import pandas as pd


data_file = Path(__file__).parent / "data" / "titanic.csv"


def load_data():
    return pd.read_csv(data_file)


def handle_missing(data):
    return data.copy()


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


if __name__ == "__main__":
    main()

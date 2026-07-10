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
    duplicate_count = data.duplicated().sum()
    print("重复记录数量：", duplicate_count)
    return data.drop_duplicates().copy()


def standardize_data(data):
    data = data.copy()
    data.columns = data.columns.str.strip().str.lower()
    data["name"] = data["name"].str.strip()
    data["sex"] = data["sex"].str.strip().str.lower()
    data["embarked"] = data["embarked"].str.strip().str.upper()

    numeric_columns = ["passengerid", "survived", "pclass", "age", "fare"]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["passengerid"] = data["passengerid"].astype("int64")
    data["survived"] = data["survived"].astype("int64")
    data["pclass"] = data["pclass"].astype("int64")
    return data


def handle_outliers(data):
    data = data.copy()
    for column in ["age", "fare"]:
        q1 = data[column].quantile(0.25)
        q3 = data[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = ((data[column] < lower) | (data[column] > upper)).sum()
        print(column, "异常值数量：", outlier_count)
        data[column] = data[column].clip(lower, upper)
    return data


def main():
    data = load_data()
    print("数据行列数：", data.shape)
    print("\n各列缺失值数量：")
    print(data.isnull().sum())

    deleted_data, filled_data, interpolated_data = handle_missing(data)
    print("\n删除缺失值后行数：", len(deleted_data))
    print("填充后缺失值总数：", filled_data.isnull().sum().sum())
    print("插值后缺失值总数：", interpolated_data.isnull().sum().sum())

    cleaned_data = remove_duplicates(interpolated_data)
    cleaned_data = standardize_data(cleaned_data)
    cleaned_data = handle_outliers(cleaned_data)

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "titanic_cleaned.csv"
    cleaned_data.to_csv(output_file, index=False, encoding="utf-8-sig")
    print("清洗后的数据已保存到：", output_file)


if __name__ == "__main__":
    main()

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

data_file = (
    Path(__file__).parent
    / "data"
    / "PRSA_Data_20130301-20170228"
    / "PRSA_Data_Aotizhongxin_20130301-20170228.csv"
)
pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]


def load_data():
    data = pd.read_csv(data_file)
    data["time"] = pd.to_datetime(data[["year", "month", "day", "hour"]])
    data = data.sort_values("time").drop_duplicates(subset=["time"])
    data[pollutants] = data[pollutants].interpolate(limit_direction="both")
    return data


def show_statistics(data):
    statistics = data[pollutants].describe().T
    correlation = data[pollutants].corr()

    print("各污染物统计指标：")
    print(statistics[["mean", "std", "min", "max"]].round(2))
    print("\n污染物相关系数：")
    print(correlation.round(2))

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    statistics.to_csv(output_dir / "air_quality_statistics.csv", encoding="utf-8-sig")
    correlation.to_csv(output_dir / "pollutant_correlation.csv", encoding="utf-8-sig")


def main():
    data = load_data()
    print("数据时间范围：", data["time"].min(), "至", data["time"].max())
    print("数据记录数：", len(data))
    show_statistics(data)


if __name__ == "__main__":
    main()

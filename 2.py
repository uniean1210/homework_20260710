from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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
output_dir = Path(__file__).parent / "output"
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

    statistics.to_csv(output_dir / "air_quality_statistics.csv", encoding="utf-8-sig")
    correlation.to_csv(output_dir / "pollutant_correlation.csv", encoding="utf-8-sig")


def plot_time_series(data):
    monthly_pm25 = data.set_index("time")["PM2.5"].resample("ME").mean()
    plt.figure(figsize=(11, 5))
    plt.plot(monthly_pm25.index, monthly_pm25, color="steelblue", marker="o", markersize=3)
    plt.title("奥体中心站PM2.5月平均浓度变化")
    plt.xlabel("时间")
    plt.ylabel("PM2.5平均浓度（微克/立方米）")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "air_quality_time_series.png", dpi=150)
    plt.close()


def plot_seasonal_changes(data):
    season_map = {
        3: "春季", 4: "春季", 5: "春季",
        6: "夏季", 7: "夏季", 8: "夏季",
        9: "秋季", 10: "秋季", 11: "秋季",
        12: "冬季", 1: "冬季", 2: "冬季",
    }
    data = data.copy()
    data["season"] = data["month"].map(season_map)
    season_order = ["春季", "夏季", "秋季", "冬季"]
    columns = ["PM2.5", "PM10", "SO2", "NO2", "O3"]
    season_data = data.groupby("season")[columns].mean().reindex(season_order)

    print("\n各季节污染物平均浓度：")
    print(season_data.round(2))
    season_data.to_csv(output_dir / "seasonal_statistics.csv", encoding="utf-8-sig")

    season_data.plot(kind="bar", figsize=(10, 6))
    plt.title("不同季节污染物平均浓度")
    plt.xlabel("季节")
    plt.ylabel("平均浓度（微克/立方米）")
    plt.xticks(rotation=0)
    plt.legend(title="污染物")
    plt.tight_layout()
    plt.savefig(output_dir / "seasonal_pollutants.png", dpi=150)
    plt.close()


def plot_scatter(data):
    plt.figure(figsize=(8, 6))
    points = plt.scatter(
        data["PM2.5"], data["PM10"], c=data["TEMP"],
        cmap="viridis", s=8, alpha=0.35
    )
    plt.colorbar(points, label="温度（℃）")
    plt.title("PM2.5与PM10浓度关系")
    plt.xlabel("PM2.5浓度（微克/立方米）")
    plt.ylabel("PM10浓度（微克/立方米）")
    plt.tight_layout()
    plt.savefig(output_dir / "pm25_pm10_scatter.png", dpi=150)
    plt.close()


def plot_heatmap(data):
    correlation = data[pollutants].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(pollutants)), pollutants)
    ax.set_yticks(range(len(pollutants)), pollutants)

    for row in range(len(pollutants)):
        for column in range(len(pollutants)):
            ax.text(column, row, f"{correlation.iloc[row, column]:.2f}",
                    ha="center", va="center", fontsize=9)

    fig.colorbar(image, ax=ax, label="相关系数")
    ax.set_title("污染物相关性热力图")
    fig.tight_layout()
    fig.savefig(output_dir / "pollutant_correlation_heatmap.png", dpi=150)
    plt.close(fig)


def main():
    data = load_data()
    output_dir.mkdir(exist_ok=True)
    print("数据时间范围：", data["time"].min(), "至", data["time"].max())
    print("数据记录数：", len(data))
    show_statistics(data)
    plot_time_series(data)
    plot_seasonal_changes(data)
    plot_scatter(data)
    plot_heatmap(data)
    print("\n图表已保存到：", output_dir)


if __name__ == "__main__":
    main()

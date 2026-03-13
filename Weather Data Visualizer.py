import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import sys
import os


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", default="cleaned_weather_data.csv",
                        help="path to your csv file")
    parser.add_argument("-o", "--output", default=".",
                        help="where to save the output files")
    parser.add_argument("--no-show", action="store_true",
                        help="skip showing plots (useful on servers)")
    return parser.parse_args()


def load_csv(path):
    if not os.path.exists(path):
        print(f"couldn't find the file: {path}")
        print("tip: use -i to point to your file, e.g.:")
        print(f"     python weather_analysis.py -i /path/to/your/file.csv")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"loaded {len(df)} rows from {path}")
    return df


def prep_data(df):
    required = ["Date", "Temperature", "Humidity", "Rainfall"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"your csv is missing these columns: {missing}")
        print(f"columns found: {list(df.columns)}")
        sys.exit(1)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    bad_dates = df["Date"].isna().sum()
    if bad_dates > 0:
        print(f"dropped {bad_dates} rows with unparseable dates")
    df = df.dropna(subset=["Date"]).copy()

    df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
    df["Humidity"] = pd.to_numeric(df["Humidity"], errors="coerce")
    df["Rainfall"] = pd.to_numeric(df["Rainfall"], errors="coerce").fillna(0)

    # fill missing temp/humidity with column average
    df["Temperature"] = df["Temperature"].fillna(df["Temperature"].mean())
    df["Humidity"] = df["Humidity"].fillna(df["Humidity"].mean())

    df["Month"] = df["Date"].dt.month

    season_map = {
        1: "Winter", 2: "Winter", 12: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }
    df["Season"] = df["Month"].map(season_map)

    return df


def show_stats(df):
    t = df["Temperature"]
    print(f"\ntemperature stats:")
    print(f"  mean   : {t.mean():.1f} C")
    print(f"  max    : {t.max():.1f} C")
    print(f"  min    : {t.min():.1f} C")
    print(f"  std    : {t.std():.1f}")

    print("\nmonthly breakdown:")
    monthly = df.groupby("Month")["Temperature"].agg(["mean", "min", "max"]).round(1)
    print(monthly.to_string())

    print("\nseasonal averages:")
    seasonal = df.groupby("Season")[["Temperature", "Humidity", "Rainfall"]].mean().round(1)
    print(seasonal.to_string())


def make_plots(df, out_dir, show):
    os.makedirs(out_dir, exist_ok=True)

    # plot 1 - temperature over time
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df["Date"], df["Temperature"], ".", markersize=10, alpha=0.6, color="tomato")
    ax.set_title("daily temperature")
    ax.set_ylabel("temp (C)")
    ax.set_xlabel("date")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "temperature_trend.png"), dpi=120)
    if show:
        plt.show()
    plt.close(fig)

    # plot 2 - rainfall per month
    monthly_rain = df.groupby("Month")["Rainfall"].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(monthly_rain.index, monthly_rain.values, color="steelblue")
    ax.set_title("total rainfall by month")
    ax.set_xlabel("month")
    ax.set_ylabel("rainfall (mm)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "monthly_rainfall.png"), dpi=120)
    if show:
        plt.show()
    plt.close(fig)

    # plot 3 - humidity vs temperature scatter
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(df["Temperature"], df["Humidity"], alpha=0.35, s=20, color="teal")
    ax.set_xlabel("temperature (C)")
    ax.set_ylabel("humidity (%)")
    ax.set_title("humidity vs temperature")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "humidity_vs_temp.png"), dpi=120)
    if show:
        plt.show()
    plt.close(fig)

    print(f"\nplots saved to: {os.path.abspath(out_dir)}")


def save_output(df, out_dir):
    out_path = os.path.join(out_dir, "cleaned_weather_data.csv")
    df.to_csv(out_path, index=False)
    print(f"cleaned data saved to: {out_path}")


def main():
    args = get_args()

    df = load_csv(args.input)
    df = prep_data(df)

    print(f"\nfirst few rows:")
    print(df[["Date", "Temperature", "Humidity", "Rainfall"]].head(3).to_string(index=False))

    show_stats(df)
    make_plots(df, args.output, not args.no_show)
    save_output(df, args.output)

    print("\nall done!")


if __name__ == "__main__":
    main()
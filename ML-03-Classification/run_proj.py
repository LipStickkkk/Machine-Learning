"""Run the complete household electricity classification experiment."""
import argparse
from load_data import read_hourly
from preprocess import prepare
from decision_tree import train_models
from plot_results import render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-data", action="store_true",
                        help="Read the cached or downloaded raw UCI archive.")
    args = parser.parse_args()
    print("Loading hourly data...", flush=True)
    hourly = read_hourly(refresh=args.refresh_data)
    train, valid, test, thresholds = prepare(hourly)
    print("Training and evaluating Decision Trees...", flush=True)
    rows = train_models(train, valid, test, thresholds)
    print("Writing plots...", flush=True)
    render(train)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

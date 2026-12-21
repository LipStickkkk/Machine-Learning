"""Run the complete household electricity classification experiment."""
from load_data import read_hourly
from preprocess import prepare
from decision_tree import train_models
from plot_results import render


def main():
    hourly = read_hourly()
    train, valid, test, thresholds = prepare(hourly)
    rows = train_models(train, valid, test, thresholds)
    render(train)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

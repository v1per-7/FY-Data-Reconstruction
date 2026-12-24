"""Screen residual CNN schedules with the historical settings."""

from fy3c.models.cnn import CNN
from fy3c.runtime import SEEDS, STRATEGY_MEMORY_FRACTION, configure_device
from fy3c.splits import samples, save, split
from fy3c.strategy import BATCH, cached, pack, train


def run():
    configure_device(STRATEGY_MEMORY_FRACTION)
    sample, stats = split("dev")
    dev = pack(sample)
    save(
        "plan.json",
        dict(
            seeds=SEEDS,
            epochs=50,
            patience=7,
            lr_reduction=0.4,
            selection="2018 dev MAE for gaps of 7 days or longer; held blocks used only after freezing",
            threshold="2 percent lower long MAE and paired interval below 0, no overall MAE loss",
            batch=BATCH,
            masks=12,
            year_windows=5000,
            training_years=[2014, 2015, 2016, 2017],
        ),
    )
    rows = []
    for tag, lr, objective in [
        ("calendar", 0.001, "mse"),
        ("random", 0.001, "mse"),
        ("dynamic", 0.001, "mse"),
        ("slow", 0.0003, "mse"),
        ("robust", 0.0003, "huber"),
    ]:
        save("progress.json", dict(stage=tag))
        if tag in ("calendar", "random"):
            b = pack(samples(tag))
            get = lambda epoch: b
        else:
            get = cached
        rows.append(train(tag, SEEDS[0], CNN, get, dev, stats, lr, objective))
    save("screen.json", rows)
    save("progress.json", dict(stage="screened"))


if __name__ == "__main__":
    run()

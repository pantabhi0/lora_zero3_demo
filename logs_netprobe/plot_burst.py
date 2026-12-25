"""Plot gradient-exchange throughput from the 10 ms NIC samples."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = Path("logs/analysis/a192/network_burst_10ms.png")


def load(rank):
    with open(HERE / f"nic_10ms_rank{rank}.csv") as fh:
        return [(float(r["timestamp"]), int(r["rx_bytes"])) for r in csv.DictReader(fh)]


def rate(data, k):
    """(window mid-time, Mbps) over k sample steps."""
    return ([(data[i][0] + data[i + k][0]) / 2 for i in range(len(data) - k)],
            [(data[i + k][1] - data[i][1]) * 8 / (data[i + k][0] - data[i][0]) / 1e6
             for i in range(len(data) - k)])


def bursts(data):
    out = []
    for (t0, n0), (t1, n1) in zip(data, data[1:]):
        if (n1 - n0) * 8 / (t1 - t0) / 1e6 > 20:
            if out and t0 - out[-1][1] < 0.1:
                out[-1][1], out[-1][2] = t1, out[-1][2] + n1 - n0
            else:
                out.append([t0, t1, n1 - n0])
    # gradient exchanges only (the model broadcast at start-up is ~1 GB)
    return [b for b in out if 30e6 < b[2] < 45e6]


# receiver's counters for each direction; the laptops' clocks differ, so each
# series is aligned on the start of its own gradient bursts
series = [("4060 to 2050", load(1), "#267de0", "-"),
          ("2050 to 4060", load(0), "#f07030", "--")]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 8))
for name, data, color, style in series:
    found = bursts(data)
    start = found[4][0]  # a typical update (near-median duration)
    t, v = rate(data, 2)
    near = [(x - start, y) for x, y in zip(t, v) if -0.15 < x - start < 0.6]
    mean = found[4][2] * 8 / (found[4][1] - found[4][0]) / 1e6
    top.plot(*zip(*near), style, color=color, linewidth=1.6,
             label=f"{name}: mean {mean:.0f} Mbps over the transfer")
    t, v = rate(data, 2)
    span = [(x - start, y) for x, y in zip(t, v) if -5 < x - start < 40]
    bottom.plot(*zip(*span), style, color=color, linewidth=1, label=name)
for ax in (top, bottom):
    ax.axhline(1000, color="#555", linestyle=":", label="1 Gbps link rate")
    ax.set(ylabel="Mbps", ylim=(0, 1100))
    ax.grid(alpha=0.25)
top.set(title="One optimizer update: one gradient exchange", xlabel="seconds from start of transfer")
top.legend(loc="upper left", fontsize=8)
bottom.set(title="Consecutive updates: short bursts, idle link in between",
           xlabel="seconds")
bottom.legend(loc="upper right", fontsize=8)
fig.suptitle("Link throughput during gradient exchange (10 ms sampling, 20 ms window)")
fig.text(0.01, 0.005, "Dedicated 10-update measurement, same code and configuration. "
         "Receiver's interface counters.", fontsize=8, color="#555")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(OUT, dpi=160)

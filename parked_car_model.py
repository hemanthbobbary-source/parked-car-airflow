"""Parked-car heat model, version 4: one cabin temperature, three fitted numbers.

Run:  python parked_car_model.py     (needs numpy, scipy, matplotlib and
                                      arya_2015_tables.csv in the same folder)

Data: Arya (2015), M.E. dissertation, Thapar University, Tables 4.1-4.3,
extracted from the PDF. Days 1, 3, 5: fans off. Days 2, 4, 6: fans on.

What is fitted
  gain   closed-car temperature rise per W/m2 of sunlight (degC per W/m2)
  tau    closed-car response time (minutes)
  phi    heat removed by the fans / heat lost by the closed car
Only the ratio phi can be found from these data, so airflow is reported as a
share of the fans' real airflow, which was not measured. The rated 98 m3/h is
for free air, so treating it as the real flow gives a likely upper limit.

Assumptions, not measurements
  - sunlight is a clear-sky estimate (Haurwitz) for Patiala; the thesis reports
    no sunlight and does not say where the car was parked
  - only 10:00-13:00 is used; 13:00-15:00 is left out. In that window the closed
    cabin cools far faster than the clear-sky sunlight allows, and the thesis does
    not explain it. This cut-off was chosen after looking at the data.

Test: learn from two pairs of days, predict the third, and rotate.
"""
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, least_squares

HERE = Path(__file__).resolve().parent
DATA = np.genfromtxt(HERE / "arya_2015_tables.csv", delimiter=",", names=True)
MIN = DATA["minutes_after_10am"]
FAN = {1: "off", 2: "on", 3: "off", 4: "on", 5: "off", 6: "on"}
AMB = {d: DATA[f"ambient_day{d}"] for d in FAN}
CABIN = {d: DATA[f"cabin_day{d}_{s}"] for d, s in FAN.items()}
DOY = {1: 142, 2: 143, 3: 144, 4: 145, 5: 147, 6: 148}
LAT, LON = 30.34, 76.39
N_USED = 19       # rows 10:00 to 13:00
ROW_1230 = 15
RATED = 98.0      # m3/h, one fan; the two fans work in series
PAIRS = [(1, 2), (3, 4), (5, 6)]


def ghi(doy, minutes):
    """Haurwitz clear-sky horizontal sunlight, W/m2."""
    b = 2 * np.pi * (doy - 81) / 364
    eot = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    hour = 10 + minutes / 60 + (4 * (LON - 82.5) + eot) / 60
    dec, lat = np.radians(23.45 * np.sin(2 * np.pi * (284 + doy) / 365)), np.radians(LAT)
    c = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(np.radians(15 * (hour - 12)))
    c = np.maximum(c, 1e-3)
    return 1098 * c * np.exp(-0.059 / c)


SUN = {d: ghi(DOY[d], MIN) for d in FAN}


def simulate(x, day, flow, rows=N_USED):
    """Cabin temperature; flow is a multiple of the fans' real airflow."""
    gain, tau, phi = x
    k, y = 1 + phi * flow, CABIN[day][0]
    out = [y]
    for i in range(rows - 1):
        for j in range(10):
            f = (j + 0.5) / 10
            outdoor = AMB[day][i] * (1 - f) + AMB[day][i + 1] * f
            sun = SUN[day][i] * (1 - f) + SUN[day][i + 1] * f
            target = outdoor + gain * sun / k
            y = target + (y - target) * math.exp(-k / tau)
        out.append(y)
    return np.array(out)


def fans(day):
    return 1 if FAN[day] == "on" else 0


def rmse(x, day):
    return float(np.sqrt(np.mean((simulate(x, day, fans(day)) - CABIN[day][:N_USED]) ** 2)))


def fit(days):
    def resid(x):
        return np.concatenate([simulate(x, d, fans(d)) - CABIN[d][:N_USED] for d in days])

    return least_squares(resid, [0.024, 20, 1], bounds=([.005, 2, .05], [.1, 300, 20]), x_scale=[.01, 10, 1]).x


def cooling(x, flow, day=3):
    return simulate(x, day, 0, ROW_1230 + 1)[-1] - simulate(x, day, flow, ROW_1230 + 1)[-1]


def flow_needed(x, target):
    return brentq(lambda s: cooling(x, s) - target, 0, 60)



def errors(x, day):
    e = simulate(x, day, fans(day)) - CABIN[day][:N_USED]
    return np.sqrt(np.mean(e ** 2)), np.mean(e), np.max(np.abs(e))


print("Held-out test: each pair of days predicted from the other four")
HELD = {}
for pair in PAIRS:
    HELD[pair] = fit([d for d in FAN if d not in pair])
    for d in pair:
        r, bias, worst = errors(HELD[pair], d)
        print(f"  day {d} fans {FAN[d]}: RMSE {r:.2f}, mean error {bias:+.2f}, largest {worst:.2f} degC")
BY_PAIR = {p: fit(p) for p in PAIRS}
ALL = fit(list(FAN))
print("Airflow needed at 12:30, percent of the fans' real airflow")
for name, x in [*BY_PAIR.items(), ("all six days", ALL)]:
    print(f"  {name}: gain {x[0]:.4f}, tau {x[1]:.1f}, phi {x[2]:.2f} | " + ", ".join(
        f"{t}: {100 * flow_needed(x, t):.0f}%" for t in (1, 3, 5, 8, 10, 12)) + f" | cooling at 100%: {cooling(x, 1):.1f} degC")

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
fig = plt.figure(figsize=(7.2, 6.6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
axes = top.subplots(1, 3, sharey=True)
hours = 10 + MIN[:N_USED] / 60
DATES = {1: "22", 2: "23", 3: "24", 4: "25", 5: "27", 6: "28"}
for ax, pair in zip(axes, PAIRS):
    for day in pair:
        off = FAN[day] == "off"
        colour, mark, line = ("#C2570C", "o", "-") if off else ("#1F5F99", "s", "--")
        ax.plot(hours, CABIN[day][:N_USED] - AMB[day][:N_USED], mark, color=colour, ms=3.5, label=f"Measured, fans {FAN[day]}")
        ax.plot(hours, simulate(HELD[pair], day, fans(day)) - AMB[day][:N_USED], line, color=colour, lw=1.6, label=f"Predicted, fans {FAN[day]}")
    ax.set(xticks=[10, 11, 12, 13], xticklabels=["10:00", "11:00", "12:00", "13:00"], xlim=(9.85, 13.15), ylim=(0, 29))
    ax.set_title(f"{DATES[pair[0]]} and {DATES[pair[1]]} May", loc="left")
    ax.grid(axis="y", color="#E6E6E6", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("Cabin minus outdoor (°C)")
axes[1].set_xlabel("Time of day")
top.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4)

b = bottom.subplots()
targets = np.linspace(0.25, 12, 48)
curves = np.array([[100 * flow_needed(x, t) for t in targets] for x in BY_PAIR.values()])
b.axhline(100, color="#6B6B6B", lw=0.8, ls=":")
b.text(0.1, 102, "Fans' full airflow", color="#5A5A5A", fontsize=8, va="bottom")
b.fill_between(targets, curves.min(0), curves.max(0), color="#CFCFCF", lw=0, label="Range when fitted to each pair of days alone")
b.plot(targets, [100 * flow_needed(ALL, t) for t in targets], color="#111111", lw=1.8, label="Fitted to all six days")
b.set(xlabel="Cooling at 12:30 compared with a closed car (°C)", ylabel="Airflow needed (% of the fans' airflow)",
      xlim=(0, 12.2), ylim=(0, 122), xticks=range(0, 13, 2), yticks=range(0, 121, 20))
b.grid(color="#E6E6E6", lw=0.6); b.set_axisbelow(True)
b.legend(loc="upper left", bbox_to_anchor=(0, 0.8))

if __name__ == "__main__":
    fig.savefig("parked_car_model_check.png")

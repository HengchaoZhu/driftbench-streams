"""Render the documented 240-run experiment with the Python standard library."""
import csv
import math
import statistics
import sys
from pathlib import Path

METHODS = {
    "B0_frozen": "Frozen ridge",
    "B1_rolling": "Rolling LASSO",
    "B3_drift_refit": "Drift refit",
    "B5_rule": "Rule controller",
}
SCENARIOS = ["Stationary", "Abrupt", "Gradual"]


def render(source):
    cells = {(f"S{i}", delay, method): {} for i in range(3)
             for delay in ("0", "5") for method in METHODS}
    with source.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cell = cells[row["scenario"], row["delay"], row["method"]]
            seed, value = int(row["seed"]), float(row["preq_mse"])
            if row["d"] != "10" or seed in cell or not math.isfinite(value) or value < 0:
                raise ValueError("Unexpected dimension, duplicate seed or invalid MSE")
            cell[seed] = value
    if any(set(group) != set(range(10)) for group in cells.values()):
        raise ValueError("Expected seeds 0 to 9 for every method, delay and scenario")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="648" viewBox="0 0 1220 648">',
             '<title>Prequential mean squared error by scenario and label delay</title>',
             '<rect width="1220" height="648" fill="#f4f8f6" rx="18"/>']

    def label(x, y, value, size=20, weight=400, color="#11383d"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-family="Arial, sans-serif" '
                     f'font-weight="{weight}" fill="{color}">{value}</text>')

    label(38, 53, "Prediction error under distribution shift", 34, 700)
    label(38, 94, "Prequential MSE   /   Lower is better   /   Mean ± SD across 10 seeds", 22)
    colors = ["#12796b", "#b25a18"]
    scale = 130 / max(statistics.mean(group.values()) for group in cells.values())
    for j, delay in enumerate(["0", "5"]):
        label(840 + j*185, 94, f"Delay {delay}", 22, 700, colors[j])
    for i, scenario in enumerate(SCENARIOS):
        x = 221 + 332*i
        label(x, 157, f"S{i}   {scenario}", 23, 700)
        for k, (method, name) in enumerate(METHODS.items()):
            y = 204 + k*108
            if i == 0:
                label(36, y+24, name, 21, 700)
            for j, delay in enumerate(["0", "5"]):
                values = cells[f"S{i}", delay, method].values()
                avg, sd = statistics.mean(values), statistics.pstdev(values)
                pos = y+j*34
                parts.append(f'<rect x="{x}" y="{pos}" width="{scale*avg:.2f}" height="17" '
                             f'fill="{colors[j]}" rx="4"/>')
                label(x+142, pos+16, f"{avg:.3f} ± {sd:.3f}", 19, 400, colors[j])
    label(38, 620, "240 runs    /    1,500 steps per stream    /    10 features    /    Shared linear scale from zero", 19)
    return "\n".join(parts + ["</svg>"])


if __name__ == "__main__":
    Path("docs/results.svg").write_text(render(Path(sys.argv[1])), encoding="utf-8")


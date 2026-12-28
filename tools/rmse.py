"""Calculate pointwise RMSE from matched rows or check published reductions."""
import argparse
import csv
import math

# Rounded aggregate values, in 10^11 electrons/m^3.
RESULTS = {
    "Ionosonde": (3.988, 1.699),
    "COSMIC-2 RO": (7.207, 2.622),
    "Swarm": (5.061, 2.142),
    "COSMIC-2 IVM": (6.550, 2.555),
}


def report(name, baseline, model):
    change = f"{100*(1-model/baseline):.1f}%" if baseline else "undefined"
    print(f"{name}: NeQuick {baseline:.3f} | IONIC {model:.3f} | reduction {change}")


def evaluate(filename):
    total_base = total_model = 0.0
    n = 0
    with open(filename, encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        for row in rows:
            try:
                obs, base, model = (float(row[k]) for k in ("observed", "nequick", "ionic"))
                if not all(map(math.isfinite, (obs, base, model))):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Invalid matched row at line {rows.line_num}") from None
            total_base += (base - obs) ** 2
            total_model += (model - obs) ** 2
            n += 1
    if not n:
        raise ValueError("No matched observations")
    report(f"{n} points", math.sqrt(total_base / n), math.sqrt(total_model / n))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", help="CSV with observed,nequick,ionic columns")
    args = parser.parse_args()
    if args.csv:
        try:
            evaluate(args.csv)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        print("Reported RMSE (10^11 electrons/m^3). Reductions use rounded values.")
        for label, values in RESULTS.items():
            report(label, *values)

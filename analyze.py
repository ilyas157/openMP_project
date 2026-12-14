#!/usr/bin/env python3
"""Read the output of run_ft3.sh and print time, speedup and efficiency.
Usage: python3 analyze.py evolution_<jobid>.out
Also writes results.csv and (if matplotlib is available) speedup.png / efficiency.png."""
import sys, re, collections

times = collections.defaultdict(list)   # (test, threads) -> list of times ; threads = 0 for SEQ
results = {}                            # (test, threads) -> set of Result lines
key = None
for line in open(sys.argv[1]):
    m = re.match(r"=== TEST (\d+) (SEQ|THREADS (\d+)) RUN", line)
    if m:
        key = (int(m.group(1)), 0 if m.group(2) == "SEQ" else int(m.group(3)))
    elif line.startswith("Time:") and key:
        times[key].append(float(line.split()[1]))
    elif line.startswith("Result:") and key:
        results.setdefault(key, set()).add(line.strip())

rows = []
for test in sorted({k[0] for k in times}):
    seq = min(times[(test, 0)])
    ref = results[(test, 0)]
    print(f"\nTest {test}   sequential time = {seq:.3f} s")
    print(f"{'threads':>8} {'time (s)':>10} {'speedup':>8} {'eff. (%)':>9}  result")
    for th in sorted(k[1] for k in times if k[0] == test and k[1] > 0):
        t = min(times[(test, th)])
        ok = "OK" if results[(test, th)] == ref else "DIFFERENT!"
        s = seq / t
        print(f"{th:>8} {t:>10.3f} {s:>8.2f} {100*s/th:>9.1f}  {ok}")
        rows.append((test, th, t, s, s / th, ok))

with open("results.csv", "w") as f:
    f.write("test,threads,time_s,speedup,efficiency,result\n")
    for r in rows:
        f.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.3f},{r[4]:.3f},{r[5]}\n")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for col, name, label in ((3, "speedup", "Speedup"), (4, "efficiency", "Parallel efficiency")):
        plt.figure(figsize=(6, 4))
        for test in sorted({r[0] for r in rows}):
            pts = [r for r in rows if r[0] == test]
            plt.plot([p[1] for p in pts], [p[col] for p in pts], marker="o", label=f"Test {test}")
        if col == 3:
            th = sorted({r[1] for r in rows})
            plt.plot(th, th, "k--", linewidth=1, label="Ideal")
        plt.xscale("log", base=2); plt.xlabel("Threads"); plt.ylabel(label)
        plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
        plt.savefig(f"{name}.png", dpi=150)
    print("\nPlots written: speedup.png, efficiency.png")
except ImportError:
    print("\n(matplotlib not found: no plots, use results.csv)")

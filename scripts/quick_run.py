"""Quick-run: the main table and the main figure of the report from the saved test runs. No data, no GPU, about a minute.

    python scripts/quick_run.py

Writes results/quick_run/final.md (Table 1, the ablation and the success metrics of the report) and
results/quick_run/results.pdf/.png (Fig. 2), then checks the table against the saved one, results/final/iwildcam/final.md.
The saved runs came from scripts/final_test.sh (3 seeds, set in scripts/run_eval.py). The intervals resample cameras with seed 0.
"""
import difflib
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "quick_run"
SAVED = REPO / "results" / "final" / "iwildcam" / "final.md"
LATENCY = REPO / "results" / "final" / "latency_mac.json"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, EYES_RESULTS=str(REPO / "results" / "final"), PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / "scripts")]))
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=REPO, env=env, check=True, stdout=subprocess.DEVNULL)
    run("scripts/summarize_final.py", "--midpoint", REPO / "results", "--latency", LATENCY, "--out", OUT / "final.md")
    run("scripts/make_figures.py", "--only-results", "--midpoint", REPO / "results", "--latency", LATENCY, "--out", OUT)
    new, old = (OUT / "final.md").read_text().splitlines(), SAVED.read_text().splitlines()
    print(f"wrote {OUT / 'final.md'} and {OUT / 'results.pdf'}")
    if new == old:
        print("the table is the same as the saved one, line for line")
    else:
        print("the table differs from the saved one:")
        print("\n".join(difflib.unified_diff(old, new, "saved", "quick-run", lineterm="", n=0)))
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Run the parameter studies in order (sequentially, so timings are not disturbed).

    python experiments/run_all.py              # all studies
    python experiments/run_all.py e03 e04      # selected ones
Results: $SIMOPT_RUNS/experiments/<study>/ (default runs/experiments)."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).parent
STUDIES = sorted(p.stem for p in HERE.glob("e[0-9]*.py"))

if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    wanted = sys.argv[1:]
    for name in STUDIES:
        if wanted and not any(name.startswith(w) for w in wanted):
            continue
        print(f"=== {name}", flush=True)
        runpy.run_path(str(HERE / f"{name}.py"), run_name="__main__")

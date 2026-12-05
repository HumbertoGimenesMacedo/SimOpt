# simopt-analysis

Reads SimOpt run directories (`run.json`, `iterations.csv`, `measurements.csv`, `field_u.csv`)
and produces publication-quality figures (vector PDF with embedded TrueType fonts, plus 600 dpi PNG).

```bash
pip install -e python
simopt-analysis summary runs/thesis/*
simopt-analysis plot runs/thesis/ode_* --out figures/
```

```python
from simopt_analysis import load_runs, figures, style
style.use()
runs = load_runs("runs/thesis/ode_*")
fig = figures.convergence(runs, x="time")
style.save(fig, "figures/ode_convergence")
```

`simopt_analysis.sweep` runs parameter grids through the `simopt` executable (sequentially, so
timings are comparable) and collects one row per run.

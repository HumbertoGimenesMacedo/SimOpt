"""E03 - adjoint solver of the Laplace problem: GMRES restart length m and the relaxation factor
of the block-SOR preconditioner. Method (preconditioned restarted GMRES) unchanged.

Run on IBFGS (thesis gamma) and GD (tau = 1e-9) at M = 32 and 64; metric: adjoint seconds and total
wall time."""
from common import calibrated, base, executable, out_dir, sweep

AXES = {
    "problem.gmres_restart": [2, 3, 4, 6, 8, 12, 16, "legacy_adaptive"],
    "problem.precond_omega": [1.0, 1.2, 1.4, 1.6, 1.8, "legacy_fit"],
}

if __name__ == "__main__":
    exe = executable()
    for meth, M, axes in (("gd", 32, AXES), ("ibfgs", 64, AXES),
                          ("gd", 64, {"problem.gmres_restart": [3, 4, 6], "problem.precond_omega": ["legacy_fit"]})):
        d = out_dir(f"e03_gmres/laplace_{meth}_M{M}")
        extra = {"problem": {"type": "laplace", "M": M, "adjoint_guess": "previous"}}
        cfg = calibrated(base("laplace", meth, M))
        cfg.update(extra)
        df = sweep.grid(exe, cfg, axes, d)
        df["adjoint_s"] = [__import__("json").load(open(p + "/run.json"))["summary"]["adjoint_seconds"] for p in df.path]
        print(df[list(axes) + ["iterations", "seconds", "adjoint_s", "adjoint_iters"]]
              .sort_values("adjoint_s").head(15).to_string(index=False))

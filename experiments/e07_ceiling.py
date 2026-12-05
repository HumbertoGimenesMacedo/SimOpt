"""E07 - ARTEA tolerance ceiling: tau <= tau_0 ("initial", Alg. 7) or unbounded ("none")."""
from common import calibrated, base, executable, out_dir, sweep

if __name__ == "__main__":
    exe = executable()
    for prob, meth, M in (("ode", "igd", 32), ("ode", "ibfgs", 32), ("laplace", "igd", 32), ("laplace", "ibfgs", 32)):
        d = out_dir(f"e07_ceiling/{prob}_{meth}_M{M}")
        df = sweep.grid(exe, calibrated(base(prob, meth, M)), {"oracle.ceil_R": ["initial", "none"], "oracle.ceil_psi": ["initial", "none"]}, d)
        print(df[["oracle.ceil_R", "oracle.ceil_psi", "iterations", "seconds", "ref_grad_norm"]].to_string(index=False))

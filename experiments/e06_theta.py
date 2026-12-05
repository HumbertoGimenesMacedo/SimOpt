"""E06 - fraction theta of the admissible step (H.13 needs theta < 1) and the scheduled
re-estimation of L. Run after E04/E05 have fixed zeta, c1' and the BFGS policy in the preset.

The Laplace objective is quadratic (its Hessian is constant), so re-estimating L changes nothing
there and `step.adapt` is swept only for the ODE. M = 64 confirms the M = 32 choice."""
from common import calibrated, base, executable, out_dir, report, sweep

THETA = [0.5, 0.8, 0.9, 0.95, 0.99]

if __name__ == "__main__":
    exe = executable()
    for prob, M, thetas in (("ode", 32, THETA), ("laplace", 32, THETA), ("ode", 64, [0.9, 0.99]),
                            ("laplace", 64, [0.9, 0.99])):
        axes = {"step.theta": thetas}
        if prob == "ode":
            axes["step.adapt"] = [True, False]
        for meth in ("gd", "igd", "ibfgs"):
            d = out_dir(f"e06_theta/{prob}_{meth}_M{M}")
            report(sweep.grid(exe, calibrated(base(prob, meth, M, max_time=300)), axes, d), axes)

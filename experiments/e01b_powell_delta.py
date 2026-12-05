"""E01b - Powell damping constant delta (s~'y >= delta y'Hy) in the inverse form.

delta = 0.2 is Powell's (1978) value; larger values damp more (Al-Baali and others use up to 0.9).
H0 = I and the test after normalization, the choices E01 favoured."""
from common import base, executable, out_dir, sweep

if __name__ == "__main__":
    exe = executable()
    for prob, M in (("ode", 32), ("ode", 64), ("laplace", 32), ("laplace", 48), ("laplace", 64)):
        d = out_dir(f"e01b_powell_delta/{prob}_M{M}")
        cfg = base(prob, "ibfgs", M, preset="thesis", direction={"curvature": "powell_damping"})
        df = sweep.grid(exe, cfg, {"direction.powell_delta": [0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95]}, d)
        print(df[["direction.powell_delta", "stop", "iterations", "seconds", "fallbacks", "ref_grad_norm"]].to_string(index=False))

"""E03b - restart length with the CGS2 Arnoldi kernel (E03 ran with MGS2), on the two cases where
the adjoint costs most: GD (tight fixed tolerance) and IBFGS at M = 64."""
from common import calibrated, base, executable, out_dir, sweep

AXES = {"problem.gmres_restart": [3, 4, 6]}

if __name__ == "__main__":
    exe = executable()
    for meth in ("gd", "ibfgs"):
        d = out_dir(f"e03b_gmres_kernels/laplace_{meth}_M64")
        df = sweep.grid(exe, calibrated(base("laplace", meth, 64, max_time=300)), AXES, d)
        print(df[["problem.gmres_restart", "iterations", "seconds", "adjoint_s", "adjoint_iters"]].to_string(index=False))

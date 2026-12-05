import argparse
import os
import matplotlib
matplotlib.use("Agg")  # Add this line before importing pyplot
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# PGF + LaTeX config
plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "text.usetex": True,
    "font.family": "serif",
    "axes.labelsize": 12,
    "font.size": 12,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "pgf.rcfonts": False,
})


def parse_vector_argument(arg_str):
    return np.fromstring(arg_str.strip("[]"), sep=' ')


def main():
    parser = argparse.ArgumentParser(description="Plot Laplace simulation result vs reference values.")
    parser.add_argument('--x', required=True, help='Flattened full-grid x-coordinates.')
    parser.add_argument('--y', required=True, help='Flattened full-grid y-coordinates.')
    parser.add_argument('--uOpt', required=True, help='Optimized solution values (flattened).')
    parser.add_argument('--xRef', required=True, help='x-coordinates of reference points.')
    parser.add_argument('--yRef', required=True, help='y-coordinates of reference points.')
    parser.add_argument('--uRef', required=True, help='Reference solution values at selected points.')
    parser.add_argument('--folder', required=True, help='Output folder for plots.')
    parser.add_argument('--filename', default="laplace_comparison_3d", help='Basename for output files (no extension).')
    parser.add_argument('--format', default='png', help='Format string: none, png, pdf, pgf, or png,pdf,pgf')
    parser.add_argument('--verbose', action='store_true', help='Print status messages if set.')

    args = parser.parse_args()
    os.makedirs(args.folder, exist_ok=True)

    # Match exactly the format strings passed from C++
    if args.format == "none":
        formats = []
    elif args.format == "png":
        formats = ["png"]
    elif args.format == "pdf":
        formats = ["pdf"]
    elif args.format == "pgf":
        formats = ["pgf"]
    elif args.format == "png,pdf,pgf":
        formats = ["png", "pdf", "pgf"]
    else:
        if args.verbose:
            print(f"❌ Unsupported format: {args.format}")
        return

    x = parse_vector_argument(args.x)
    y = parse_vector_argument(args.y)
    uOpt = parse_vector_argument(args.uOpt)
    xRef = parse_vector_argument(args.xRef)
    yRef = parse_vector_argument(args.yRef)
    uRef = parse_vector_argument(args.uRef)

    # Infer grid shape
    N = int(np.sqrt(len(x)))
    assert N * N == len(x), "x and y must form a square grid."

    X = x.reshape((N, N))
    Y = y.reshape((N, N))
    U = uOpt.reshape((N, N))

    # Create 3D figure
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')

    cmap = plt.get_cmap('viridis')
    ax.plot_surface(X, Y, U, cmap=cmap, edgecolor='none', alpha=0.9, antialiased=True)

    ax.scatter(xRef, yRef, uRef, color='red', edgecolors='black', s=40,
               label=r"$u(x,y;\mathbf{z}_{\mathrm{ref}})$", depthshade=False)

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title("Optimized Solution Surface with Reference Points")
    ax.set_zlabel(r"$u(x,y;\mathbf{z}_{\mathrm{opt}})$", labelpad=15)
    ax.zaxis.label.set_visible(True)
    ax.view_init(elev=35, azim=-120)
    ax.legend(loc='upper left', frameon=False)
    plt.subplots_adjust(left=0.1, right=0.95, bottom=0.1, top=0.95)

    base = os.path.join(args.folder, args.filename)
    for fmt in formats:
        path = f"{base}.{fmt}"
        fig.savefig(path, dpi=300 if fmt == 'png' else None, bbox_inches=None)
        if args.verbose:
            print(f"✅ Plot saved to {path}")


if __name__ == "__main__":
    main()

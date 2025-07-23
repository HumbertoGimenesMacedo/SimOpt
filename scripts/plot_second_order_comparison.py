import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

# LaTeX + PGF + serif config
plt.rcParams.update({
    "text.usetex": True,
    "pgf.texsystem": "pdflatex",
    "font.family": "serif",
    "font.size": 12,
    "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{bm}
    """,
})


def parse_vector_argument(arg_str):
    return np.fromstring(arg_str.strip().strip('[]'), sep=' ')


def main():
    parser = argparse.ArgumentParser(description="Generate PNG, PDF, and/or PGF plot of optimized solution vs reference samples.")
    parser.add_argument('--grid', required=True, help='Full grid coordinates.')
    parser.add_argument('--xRef', required=True, help='Sampled reference x-coordinates.')
    parser.add_argument('--uRef', required=True, help='Reference solution values.')
    parser.add_argument('--uOpt', required=True, help='Optimized solution on the grid.')
    parser.add_argument('--folder', default='outputs/', help='Folder to save the plots.')
    parser.add_argument('--filename', default='uOpt_vs_uRef', help='Base filename (without extension).')
    parser.add_argument('--format', default='png', help='Format string: none, png, pdf, pgf, or png,pdf,pgf')

    args = parser.parse_args()

    # Accept exact strings used in C++ enum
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
        print(f"❌ Unsupported format: {args.format}")
        return

    grid = parse_vector_argument(args.grid)
    xRef = parse_vector_argument(args.xRef)
    uRef = parse_vector_argument(args.uRef)
    uOpt = parse_vector_argument(args.uOpt)

    os.makedirs(args.folder, exist_ok=True)

    plt.figure(figsize=(6, 4))

    deep_blue = '#1f4e79'
    plt.plot(grid, uOpt, label=r"$u(x;\mathbf{z}_{\mathrm{opt}})$", linewidth=1.8, color=deep_blue)
    plt.plot(xRef, uRef, 'o', label=r"$u(x;\mathbf{z}_{\mathrm{ref}})$ (samples)",
             markersize=5, markeredgewidth=0.8, markeredgecolor='black', color='red')

    plt.xlabel(r"$x$", fontsize=14)
    plt.ylabel(r"$u(x;\mathbf{z})$", fontsize=14)

    plt.grid(axis='y', which='both', linestyle='--', linewidth=0.6)
    plt.tick_params(axis='both', direction='in', length=6, width=1, top=False, right=False)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    plt.legend(fontsize=12, loc='best', frameon=False, handlelength=2)
    plt.tight_layout()

    base_path = os.path.join(args.folder, args.filename)

    for fmt in formats:
        path = f"{base_path}.{fmt}"
        dpi = 300 if fmt == 'png' else None
        plt.savefig(path, bbox_inches='tight', dpi=dpi)
        icon = {"png": "🖼️", "pdf": "📄", "pgf": "📊"}.get(fmt, "💾")
        print(f"{icon} Saved to: {path}")


if __name__ == "__main__":
    main()

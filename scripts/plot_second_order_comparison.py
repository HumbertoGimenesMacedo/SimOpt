import argparse
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 12,
    "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{bm}
    """,
})


def parse_vector_argument(arg_str):
    return np.fromstring(arg_str.strip('[]'), sep=' ')


def main():
    parser = argparse.ArgumentParser(description="Plot optimized solution against reference samples.")
    parser.add_argument('--grid', required=True, help='Full grid coordinates.')
    parser.add_argument('--xRef', required=True, help='Sampled reference x-coordinates.')
    parser.add_argument('--uRef', required=True, help='Reference solution values.')
    parser.add_argument('--uOpt', required=True, help='Optimized solution on the grid.')
    parser.add_argument('--folder', default='outputs/', help='Folder to save the plot.')

    args = parser.parse_args()

    grid = parse_vector_argument(args.grid)
    xRef = parse_vector_argument(args.xRef)
    uRef = parse_vector_argument(args.uRef)
    uOpt = parse_vector_argument(args.uOpt)

    folder = args.folder
    os.makedirs(folder, exist_ok=True)

    plt.figure(figsize=(6, 4))

    plt.plot(grid, uOpt, label=r"$u_{\mathrm{opt}}(x)$", linewidth=1.8, color='tab:blue')
    plt.plot(xRef, uRef, 'o', label=r"$u_{\mathrm{ref}}(x)$ (samples)", markersize=6, color='tab:orange')

    plt.xlabel(r"$x$")
    plt.ylabel(r"$u(x)$")
    plt.title(r"Optimized Solution vs Reference Samples")

    plt.grid(True, which='both', linestyle='--', linewidth=0.6)
    plt.legend()
    plt.tight_layout()

    pdf_path = os.path.join(folder, "uOpt_vs_uRef.pdf")
    png_path = os.path.join(folder, "uOpt_vs_uRef.png")

    plt.savefig(pdf_path, bbox_inches='tight')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')

    print(f"📄 Plot saved to: {pdf_path} and {png_path}")
    #plt.show()


if __name__ == "__main__":
    main()

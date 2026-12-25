"""Draw the comparison of the sampled extreme eigenvalues with Tracy-Widom.

Writes fig_density.tex (the limiting spectral density) and, from the files
extremes_n<n>.csv made by sim.py, fig_sim.tex and stats.txt.
Needs numpy and scipy. Run as: python3 figures.py
"""
import numpy as np
from scipy.special import airy

SIZES = [50, 100, 200, 400]
tau = (-3 + np.sqrt(33)) / 12
Phi = (1 + 2 * tau) ** 2 * (1 + tau) ** 2
E = np.sqrt(Phi / tau)
beta = 4 * np.sqrt(Phi / (26 + 72 * tau + 48 * tau ** 2))
NODES, WEIGHTS = np.polynomial.legendre.leggauss(60)


def F2(s):
    """det(I - K_Airy) on (s, infinity), by Gauss-Legendre quadrature."""
    top = max(s + 12.0, 6.0)
    x = s + (NODES + 1) * (top - s) / 2
    w = np.sqrt(WEIGHTS * (top - s) / 2)
    ai, aip = airy(x)[0], airy(x)[1]
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    K = (ai[:, None] * aip[None, :] - aip[:, None] * ai[None, :]) / diff
    np.fill_diagonal(K, aip ** 2 - x * ai ** 2)
    return np.linalg.det(np.eye(len(x)) - w[:, None] * K * w[None, :])


def law_moments(cdf, grid):
    mid = (grid[1:] + grid[:-1]) / 2
    p = np.diff(cdf)
    mean = (mid * p).sum()
    var = ((mid - mean) ** 2 * p).sum() - (grid[1] - grid[0]) ** 2 / 12
    return mean, np.sqrt(var)


def path(xs, ys):
    return " -- ".join("(%.3f,%.3f)" % (x, y) for x, y in zip(xs, ys))


def density(x_max, points=400):
    """Density of xyz+zyx, from G^2 (zG+1)^2 = 2 (zG-1), G the Cauchy transform.

    At each x the root is followed down from a point far above the real axis.
    """
    xs = x_max * np.sin(np.linspace(-np.pi / 2, np.pi / 2, points))
    heights = np.concatenate((np.geomspace(50, 1e-9, 900), [0.0]))
    out = []
    for x in xs:
        g = 1 / (x + 50j)
        for height in heights:
            z = x + 1j * height
            roots = np.roots([z * z, 2 * z, 1, -2 * z, 2])
            g = roots[np.argmin(abs(roots - g))]
        out.append(max(-g.imag / np.pi, 0.0))
    return xs, np.array(out)


def draw_density():
    xs, rho = density(E)
    mass = (((rho[1:] + rho[:-1]) / 2) * np.diff(xs)).sum()
    for gap in (1e-3, 1e-4):
        x = E - gap
        g = 1 / (x + 50j)
        for height in np.concatenate((np.geomspace(50, 1e-10, 2000), [0.0])):
            z = x + 1j * height
            roots = np.roots([z * z, 2 * z, 1, -2 * z, 2])
            g = roots[np.argmin(abs(roots - g))]
        print("edge gap %.0e: density/sqrt(gap) %.6f, beta/(pi E^1.5) %.6f"
              % (gap, -g.imag / np.pi / np.sqrt(gap), beta / (np.pi * E ** 1.5)))
    print("mass of density %.6f, density at 0 %.6f"
          % (mass, rho[np.argmin(abs(xs))]))
    keep = slice(None, None, 4)
    px = np.append(xs[keep], xs[-1])
    py = np.append(rho[keep], rho[-1])
    out = ["\\begin{tikzpicture}[x=1.45cm,y=7cm]",
           "\\draw[->] (-4.4,0) -- (4.5,0) node[right] {\\small $x$};",
           "\\draw[->] (0,0) -- (0,0.52);"]
    for t, name in ((-E, "$-E$"), (E, "$E$"), (-2, "$-2$"), (2, "$2$")):
        out.append("\\draw (%.3f,0) -- (%.3f,-0.012) node[below] {\\small %s};"
                   % (t, t, name))
    out.append("\\draw (0,0.2) -- (-0.07,0.2) node[left] {\\small $0.2$};")
    out.append("\\draw[line width=0.8pt] %s;" % path(px, py))
    for t, side in ((-E, 1), (E, -1)):
        out.append("\\draw[->] (%.3f,0.16) node[above] {\\small edge} -- (%.3f,0.025);"
                   % (t + side * 0.35, t + side * 0.02))
    out.append("\\end{tikzpicture}")
    open("fig_density.tex", "w").write("\n".join(out) + "\n")


def main():
    draw_density()
    grid = np.linspace(-9, 5, 2801)
    cdf = np.array([F2(s) for s in grid])
    data = {}
    for n in SIZES:
        ev = np.loadtxt("extremes_n%d.csv" % n, delimiter=",", skiprows=1)
        L = (beta * n) ** (2 / 3)
        data[n] = (L * (ev[:, 0] / E - 1), L * (-ev[:, 1] / E - 1))

    lines = []
    mean, sd = law_moments(cdf, grid)
    m2, s2 = law_moments(cdf ** 2, grid)
    lines.append("F2 mean %.4f sd %.4f; F2^2 mean %.4f sd %.4f" % (mean, sd, m2, s2))
    for n in SIZES:
        top, bot = data[n]
        norm = np.maximum(top, bot)
        lines.append(
            "n %4d samples %6d  top mean %.3f sd %.3f  bottom mean %.3f sd %.3f"
            "  corr %.3f  norm mean %.3f sd %.3f"
            % (n, len(top), top.mean(), top.std(), bot.mean(), bot.std(),
               np.corrcoef(top, bot)[0, 1], norm.mean(), norm.std()))
    open("stats.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    styles = {50: "densely dotted", 100: "dashed", 400: "solid"}
    out = ["\\begin{tikzpicture}[x=0.82cm,y=4.2cm]"]
    panels = [(0.0, "$\\mathsf L_n(\\lambda_{\\max}(M_n)/E-1)$", cdf, False),
              (8.7, "$\\mathsf L_n(\\|M_n\\|/E-1)$", cdf ** 2, True)]
    xs = np.linspace(-5, 2, 71)
    for shift, label, limit, is_norm in panels:
        out.append("\\begin{scope}[xshift=%.2fcm]" % (shift * 0.82))
        out.append("\\draw[->] (-5,0) -- (2.4,0);")
        out.append("\\draw[->] (-5,0) -- (-5,1.08);")
        for t in range(-4, 3, 2):
            out.append("\\draw (%d,0) -- (%d,-0.02) node[below] {\\scriptsize $%d$};"
                       % (t, t, t))
        for t in (0.5, 1.0):
            out.append("\\draw (-5,%.1f) -- (-5.1,%.1f) node[left] {\\scriptsize $%.1f$};"
                       % (t, t, t))
        out.append("\\node at (-1.5,-0.21) {\\small %s};" % label)
        out.append("\\draw[line width=1.6pt,black!30] %s;"
                   % path(xs, np.interp(xs, grid, limit)))
        for n, style in styles.items():
            top, bot = data[n]
            values = np.sort(np.maximum(top, bot) if is_norm else top)
            emp = np.searchsorted(values, xs, side="right") / len(values)
            out.append("\\draw[%s,line width=0.6pt] %s;" % (style, path(xs, emp)))
        out.append("\\end{scope}")
    out.append("\\begin{scope}[xshift=0cm]")
    y = 1.0
    for text, style in [("limit", "line width=1.6pt,black!30"),
                        ("$n=50$", "densely dotted,line width=0.6pt"),
                        ("$n=100$", "dashed,line width=0.6pt"),
                        ("$n=400$", "solid,line width=0.6pt")]:
        out.append("\\draw[%s] (-4.8,%.2f) -- (-4.1,%.2f) node[right,black] {\\scriptsize %s};"
                   % (style, y, y, text))
        y -= 0.09
    out.append("\\end{scope}")
    out.append("\\end{tikzpicture}")
    open("fig_sim.tex", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()

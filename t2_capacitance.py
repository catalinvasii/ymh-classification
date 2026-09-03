#!/usr/bin/env python3
"""
t2_capacitance.py  --  computes the table in Section 10 of

    "Yang-Mills-Higgs Classification: A Geometric Theory of Binary Labels
     on Non-Contractible Spaces"  (arXiv:2607.00999)

Claim tested
------------
On T^2 there are four flat Z_2-bundles, indexed by the holonomy pair
(rho(e_1), rho(e_2)) in Z_2 x Z_2.  In dimension n=2 points have zero
H^1-capacity, so the UNREGULARISED constrained infimum is 0 on every
bundle; the comparison must be made in the regularised (Matern) theory.
This script solves the covariant capacitance system

    E_min = y^T K^{-1} y ,    K_ij = G(x_i - x_j)

in each sector, where G is the Green's function of (Delta + kappa^2)^nu
with the appropriate (anti)periodicity:

    G_(s1,s2)(x) = (1/L^2) sum_{m,n} exp(2 pi i ((m+s1/2)a + (n+s2/2)b)/L)
                                     / (lambda_mn + kappa^2)^nu

with s_i = 0 periodic, s_i = 1 antiperiodic.

Result reported in Section 10:
    E_min(double Mobius) < E_min(single Mobius) < E_min(trivial),
robust across (nu, kappa) and across rectangle geometries; the two
single-Mobius bundles are exactly degenerate iff a = b.

Requires: numpy.   Run:  python3 t2_capacitance.py
"""

import numpy as np

L = 2 * np.pi

SECTORS = {
    "trivial   L_0":        (0, 0),
    "Mobius-a  L_sigma1":   (1, 0),
    "Mobius-b  L_sigma2":   (0, 1),
    "double    L_s1s2":     (1, 1),
}


def green(dx, dy, s1, s2, nu, kappa, Nmode=400):
    """Green's function of (Delta+kappa^2)^nu in sector (s1,s2)."""
    m = np.arange(-Nmode, Nmode + 1)
    M, N = np.meshgrid(m, m, indexing="ij")
    kx = 2 * np.pi * (M + s1 / 2) / L
    ky = 2 * np.pi * (N + s2 / 2) / L
    lam = kx**2 + ky**2
    return np.sum(np.cos(kx * dx + ky * dy) / (lam + kappa**2) ** nu) / (L * L)


def Emin(sector, pts, ys, nu, kappa, Nmode=400):
    """Constrained matter minimum  E = y^T K^{-1} y."""
    s1, s2 = sector
    n = len(pts)
    K = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            K[i, j] = green(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1],
                            s1, s2, nu, kappa, Nmode)
    y = np.asarray(ys, float)
    return float(y @ np.linalg.solve(K, y))


def xor_config(a, b):
    pts = [(a, b), (L - a, b), (a, L - b), (L - a, L - b)]
    ys = [+1, -1, -1, +1]
    return pts, ys


def main():
    print("XOR on T^2 (L = 2*pi), square configuration a = b = L/4")
    print("E_min = y^T K^{-1} y for the regularised covariant Matern kernel")
    print("=" * 68)
    pts, ys = xor_config(L / 4, L / 4)
    for nu in (2, 3):
        for kappa in (0.5, 1.0):
            print(f"\n--- nu = {nu}, kappa = {kappa} ---")
            res = {name: Emin(s, pts, ys, nu, kappa) for name, s in SECTORS.items()}
            for name, E in res.items():
                print(f"    {name:22s} E_min = {E:12.4f}")
            print(f"    -> selected: {min(res, key=res.get)}")

    print("\n\nRobustness: is the double-Mobius bundle strictly lowest?")
    print("(nu = 2, kappa = 0.5, various rectangles)")
    all_ok = True
    for fa in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        for fb in (0.10, 0.25, 0.40):
            pts, ys = xor_config(fa * L, fb * L)
            res = {n_: Emin(s, pts, ys, 2, 0.5, Nmode=300)
                   for n_, s in SECTORS.items()}
            dbl = res["double    L_s1s2"]
            ok = dbl < min(v for k, v in res.items() if k != "double    L_s1s2") - 1e-9
            all_ok &= ok
            if not ok:
                print(f"    FAIL at (a,b)=({fa},{fb}): {res}")
    print(f"    double-Mobius strictly lowest in all tested geometries: {all_ok}")


if __name__ == "__main__":
    main()

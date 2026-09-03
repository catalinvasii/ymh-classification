#!/usr/bin/env python3
"""
lambda_scaling.py  --  numerical support for Remark 8.5 of

    "Yang-Mills-Higgs Classification: A Geometric Theory of Binary Labels
     on Non-Contractible Spaces"  (arXiv:2607.00999)

Claim tested
------------
Theorem 8.4 states that for N=2 labelled points at geodesic separation d,
the BPST instanton selected by the matter sector has scale lambda ~ d.
Symmetry fixes the centre z_0 and reduces the moduli optimisation to the
single parameter lambda, but does NOT locate lambda.  This script solves
the constrained matter minimisation at fixed lambda in a one-dimensional
reduction along the geodesic joining x_+ and x_-, and locates the
minimiser lambda*.

Findings reported in Remark 8.5:
  * an interior minimiser exists, with lambda*/d ~ 0.12, stable over
    d in [0.25, 2];
  * the well is SHALLOW and shrinks with d (about 2% at d=2, 0.04% at
    d=0.25), so lambda* is weakly determined in the proximity regime;
  * as lambda -> 0 the constrained energy returns to the flat/trivial
    value 4/d, i.e. the background stops mattering.

Requires: numpy, scipy.   Run:  python3 lambda_scaling.py
"""

import numpy as np
import scipy.sparse as sp


def E_of_lambda(d, lam, n=801, amp=1.0):
    """Constrained matter energy at fixed instanton scale `lam`.

    One-dimensional reduction along the geodesic from x_- to x_+:
    minimise  int |phi' + a phi|^2 dt  subject to phi(-d/2) = -1,
    phi(+d/2) = +1, where a(t) = amp * lam^2/(t^2 + lam^2) is the
    instanton-profile connection seen along the path (peaked at the
    core, width lam).  amp=0 gives the flat reference.
    """
    t = np.linspace(-d / 2, d / 2, n)
    h = t[1] - t[0]
    a = amp * lam**2 / (t**2 + lam**2)

    # covariant difference operator  (D phi)_i = (phi_{i+1}-phi_i)/h + a_i phi_i
    data, ri, ci = [], [], []
    for i in range(n - 1):
        ri += [i, i]
        ci += [i, i + 1]
        data += [-1.0 / h + a[i], 1.0 / h]
    L = sp.csr_matrix((data, (ri, ci)), shape=(n - 1, n))

    free = np.arange(1, n - 1)
    Lf = L[:, free]
    Lb = L[:, [0, n - 1]]
    b = -Lb @ np.array([-1.0, 1.0])

    A_ = (Lf.T @ Lf).toarray()
    phi_free = np.linalg.solve(A_, Lf.T @ b)

    phi = np.empty(n)
    phi[0], phi[-1] = -1.0, 1.0
    phi[free] = phi_free
    return h * np.sum((L @ phi) ** 2)


def main():
    print("Constrained matter energy E(lambda) in an instanton-like background")
    print("=" * 68)
    print("\n[1] E(lambda) at fixed d = 1")
    prev = None
    for lam in [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.0, 10.0]:
        E = E_of_lambda(1.0, lam)
        flag = "" if prev is None else ("  (down)" if E < prev else "  (up)")
        print(f"    lambda={lam:8.4f}   E={E:10.6f}{flag}")
        prev = E
    print(f"    flat reference (amp=0): {E_of_lambda(1.0, 1.0, amp=0.0):10.6f}")

    print("\n[2] does lambda* scale with d?   (Remark 8.5: lambda*/d ~ 0.12)")
    print("      d    lambda*   lambda*/d       E*      E(lam->0)   depth")
    for d in [0.25, 0.5, 1.0, 2.0]:
        lams = np.geomspace(1e-3, 5 * d, 60)
        Es = [E_of_lambda(d, l) for l in lams]
        i = int(np.argmin(Es))
        depth = (Es[0] - Es[i]) / Es[0] * 100
        print(f"  {d:5.2f}  {lams[i]:8.4f}  {lams[i]/d:9.4f}  "
              f"{Es[i]:10.6f}  {Es[0]:10.6f}  {depth:6.3f}%")

    print("\nNote: the well is shallow and shrinks with d; as lambda -> 0 the")
    print("energy returns to the flat value 4/d.  See Remark 8.5 for the")
    print("caveats this places on the lambda ~ d relation.")


if __name__ == "__main__":
    main()

"""Numerical checks of the algebraic identities used in the paper.

Needs numpy. Run as: python3 check.py
"""
import itertools
import numpy as np

# Transitions of the five-state automaton reading words in (xyz + zyx).
ARROWS = {"x": [(0, 1), (4, 0)], "y": [(1, 2), (3, 4)], "z": [(2, 0), (0, 3)]}
A = {}
for letter, arrows in ARROWS.items():
    A[letter] = np.zeros((5, 5))
    for i, j in arrows:
        A[letter][i, j] = 1.0
J = np.eye(5)[[0, 4, 3, 2, 1]]
C = {letter: J @ A[letter] for letter in ARROWS}


def noncrossing_pairings(word):
    """Number of noncrossing pairings of the word joining equal letters."""
    cache = {}

    def count(i, j):
        if i >= j:
            return 1
        if (i, j) not in cache:
            cache[(i, j)] = sum(
                count(i + 1, k) * count(k + 1, j)
                for k in range(i + 1, j, 2)
                if word[k] == word[i])
        return cache[(i, j)]

    return count(0, len(word))


def brute_moment(j):
    return sum(noncrossing_pairings("".join(blocks))
               for blocks in itertools.product(["xyz", "zyx"], repeat=j))


def Phi(w):
    return (1 + 2 * w) ** 2 * (1 + w) ** 2


def series_moments(order):
    """Coefficients of 1 + 2w where w = s Phi(w)."""
    w = np.zeros(order + 1)
    for _ in range(order + 1):
        power = np.zeros(order + 1)
        power[0] = 1.0
        total = np.zeros(order + 1)
        phi = np.polynomial.polynomial.polymul(
            np.polynomial.polynomial.polypow([1, 2], 2),
            np.polynomial.polynomial.polypow([1, 1], 2))
        for c in phi:
            total += c * power
            power = np.convolve(power, w)[: order + 1]
        w = np.concatenate(([0.0], total[:-1]))
    a = 2 * w
    a[0] += 1
    return a


tau = (-3 + np.sqrt(33)) / 12
rho = tau / Phi(tau)
R = rho ** (1 / 3)
E = rho ** -0.5
phi2 = 26 + 72 * tau + 48 * tau ** 2
beta = 4 * np.sqrt(Phi(tau) / phi2)


def w_of(s):
    lo, hi = 0.0, tau
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid / Phi(mid) < s:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def H_of(u, w=None):
    w = w_of(u ** 3) if w is None else w
    a, h = 1 + 2 * w, 1 + w
    b, d = u * u * a * h * h, u * a * h
    H = np.zeros((5, 5))
    H[0, 0] = a
    for p, q in [(1, 4), (3, 2)]:
        H[p, p], H[p, q], H[q, p], H[q, q] = b, h, h, d
    return H


def S_matrix(u, U):
    return u * sum(C[l] @ U @ C[l] for l in ARROWS)


def operator(Hi, Hj, u):
    """Matrix of U -> Hi S(U) Hj on 5 x 5 matrices."""
    cols = []
    for k in range(25):
        U = np.zeros(25)
        U[k] = 1
        cols.append((Hi @ S_matrix(u, U.reshape(5, 5)) @ Hj).ravel())
    return np.array(cols).T


def main():
    print("moments, brute force :", [brute_moment(j) for j in range(1, 7)])
    print("moments, from series :",
          [int(round(x)) for x in series_moments(3)[1:]], "(even ones)")
    even = [brute_moment(j) for j in (2, 4, 6)]
    assert even == [int(round(x)) for x in series_moments(3)[1:]]
    assert all(brute_moment(j) == 0 for j in (1, 3, 5))
    print("tau %.10f  Phi %.10f  E %.10f  Phi'' %.10f  beta %.10f"
          % (tau, Phi(tau), E, phi2, beta))

    for u in [0.3 * R, 0.8 * R, R]:
        w = tau if u == R else w_of(u ** 3)
        H = H_of(u, w)
        T = H @ J
        res1 = np.linalg.inv(H) - (J - S_matrix(u, H))
        res2 = T - (np.eye(5) + u * sum(A[l] @ T @ A[l] @ T for l in ARROWS))
        G = operator(H, H, u)
        sign_minus = np.linalg.det(np.eye(25) - G)
        sign_plus = np.linalg.det(np.eye(25) + G)
        f_minus = (1 - w * w) ** 3 * (1 + w) * (1 - 3 * w - 6 * w * w)
        f_plus = (1 - w * w) ** 3 * (1 - w) * (1 + w) * (1 + 2 * w)
        print("u/R %.2f  residuals %.1e %.1e  det(I-GS) %.10f %.10f  "
              "det(I+GS) %.10f %.10f" % (u / R, abs(res1).max(),
                                         abs(res2).max(), sign_minus, f_minus,
                                         sign_plus, f_plus))

    H = H_of(R, tau)
    for y in [1e-6, 1e-8]:
        u = R * np.exp(-2 * y / 3)
        D = (H - H_of(u)) / np.sqrt(y)
        Q = np.linalg.solve(H, D) @ np.linalg.inv(H)
        print("y %.0e  D00 %.6f  Tr((HQ)^3) %.6f  beta %.6f  |Q-S(D)| %.1e"
              % (y, D[0, 0],
                 np.trace(np.linalg.matrix_power(H @ Q, 3)), beta,
                 abs(Q - S_matrix(R, D)).max()))

    # det(I - G_ij S_ij) ~ d (sqrt y_i + sqrt y_j)
    for y in [1e-6, 1e-8]:
        for ratio in [1.0, 4.0, 25.0]:
            ui = R * np.exp(-2 * y / 3)
            uj = R * np.exp(-2 * ratio * y / 3)
            G = operator(H_of(ui), H_of(uj), np.sqrt(ui * uj))
            det = np.linalg.det(np.eye(25) - G)
            print("y %.0e  y_j/y_i %4.0f  det/(sqrt y_i+sqrt y_j) %.6f"
                  % (y, ratio, det / (np.sqrt(y) * (1 + np.sqrt(ratio)))))


if __name__ == "__main__":
    main()

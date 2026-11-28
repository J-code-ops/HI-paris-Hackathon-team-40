"""Calage sur le leaderboard pour le CCC de Lin (métrique confirmée le 28/11).

Notation (une cible à la fois) : y la vraie note du test, ȳ sa moyenne, τ² sa variance ; u = T0 − T̄0 (T0 centré
sur le test), ν = Var u (connu) ; κ = Cov(u, y) (inconnu). Une soumission p de moyenne p̄ et de variance V_p a
    CCC = 2·Cov(y, p) / (τ² + V_p + (ȳ − p̄)²).
Si p = m + λ·u exactement : Cov(y, p) = λκ, p̄ = m, V_p = λ²ν, d'où le système **linéaire** en (κ, S = τ² + ȳ², ȳ) :
    (2λ_i / C_i)·κ − S + 2·m_i·ȳ = m_i² + λ_i²·ν.
Avec sub01 (m, 1), sub02 (m, 2,5), sub03 (m + δ, 1), formules fermées (consigne du 28/11) :
    κ  = ν(λ2² − λ1²) / (2λ2/C2 − 2λ1/C1)
    ȳ  = m + δ/2 − (κ/δ)(1/C3 − 1/C1)
    τ² = 2κ/C1 − ν − (ȳ − m)²
**Statistiques exactes des fichiers** (méthode par défaut) : le bornage [0,1] imposé par le format touche 3 % des
valeurs de sub02 et 0,13 % de sub03 ; p n'est alors plus exactement m + λu. On remplace m_i par p̄_i, λ_i²ν par
V_p,i et λ_i par β_i = Cov(p_i, u)/ν (projection de p_i sur u ; hypothèse : la partie de p_i orthogonale à u,
créée par le bornage, n'est pas corrélée à y). Le système reste linéaire ; moindres carrés s'il y a plus de
3 soumissions affines en T0. Sans bornage, les deux méthodes coïncident exactement.
Optimum pour un candidat u_j : p = ȳ + sign(κ_j)·(τ/√ν_j)·u_j, CCC* = ρ_j = κ_j/(τ√ν_j).
Mesure d'un candidat j soumis calé : κ_j = C_j·(τ² + V_p + (ȳ − p̄)²)/(2β_j) (= C_j(τ² + λ²ν_j)/(2λ) sans bornage).
Mélange : w* = Σ⁻¹κ, ré-étiré à l'écart-type τ ; CCC attendu = √(κᵀΣ⁻¹κ)/τ.
L'arrondi des scores affichés (± 0,5 sur la dernière décimale) est propagé par Monte-Carlo. Tout en float64.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class SubStats:
    """Statistiques exactes d'une soumission p (sur le test) relativement à un candidat centré u."""

    mean: float      # p̄
    var: float       # V_p (population)
    beta: float      # Cov(p, u) / Var(u)

    @classmethod
    def of(cls, p: np.ndarray, u: np.ndarray) -> "SubStats":
        p, u = np.asarray(p, np.float64), np.asarray(u, np.float64)
        uc = u - u.mean()
        return cls(float(p.mean()), float(p.var()), float(np.mean((p - p.mean()) * uc) / np.mean(uc ** 2)))


@dataclass
class Moments:
    """Moments de la cible déduits du leaderboard (une dimension)."""

    ybar: float
    tau2: float
    kappa: float     # Cov(u_T0, y)
    nu: float        # Var(u_T0)
    method: str

    @property
    def tau(self) -> float:
        return float(np.sqrt(self.tau2)) if self.tau2 > 0 else float("nan")

    @property
    def rho(self) -> float:
        """Corrélation y–T0 = CCC maximal atteignable avec T0 calé."""
        return float(self.kappa / (self.tau * np.sqrt(self.nu)))

    def as_dict(self) -> dict:
        return {**asdict(self), "tau": self.tau, "rho_T0": self.rho}


def predicted_ccc(st: SubStats, kappa_u: float, m: Moments) -> float:
    """CCC prévu d'une soumission de statistiques `st` (Cov(y, p) ≈ β·κ_u)."""
    return float(2 * st.beta * kappa_u / (m.tau2 + st.var + (m.ybar - st.mean) ** 2))


def closed_form(C1: float, C2: float, C3: float, m: float, nu: float, lam1: float = 1.0, lam2: float = 2.5,
                delta: float = 0.10) -> Moments:
    """Formules fermées de la consigne (soumissions supposées exactement affines, sans bornage)."""
    kappa = nu * (lam2 ** 2 - lam1 ** 2) / (2 * lam2 / C2 - 2 * lam1 / C1)
    ybar = m + delta / 2 - (kappa / delta) * (1 / C3 - 1 / C1)
    tau2 = 2 * kappa / C1 - nu - (ybar - m) ** 2
    return Moments(float(ybar), float(tau2), float(kappa), float(nu), "formule fermée")


def solve_exact(C: list[float], stats: list[SubStats], nu: float) -> Moments:
    """Système linéaire en (κ, S, ȳ) avec les statistiques exactes des fichiers ; moindres carrés si n > 3.

    Ligne i : (2β_i/C_i)·κ − S + 2·p̄_i·ȳ = V_p,i + p̄_i²  (S = τ² + ȳ²).
    """
    A = np.array([[2 * s.beta / c, -1.0, 2 * s.mean] for c, s in zip(C, stats)], np.float64)
    b = np.array([s.var + s.mean ** 2 for s in stats], np.float64)
    x = np.linalg.solve(A, b) if len(C) == 3 else np.linalg.lstsq(A, b, rcond=None)[0]
    kappa, S, ybar = x
    return Moments(float(ybar), float(S - ybar ** 2), float(kappa), float(nu),
                   "statistiques exactes" + (" (moindres carrés)" if len(C) > 3 else ""))


def checks(m: Moments) -> list[str]:
    """Contrôles de vraisemblance : τ² > 0, ȳ ∈ [0,1], |ρ_T0| ≤ 1."""
    alerts = []
    if not m.tau2 > 0:
        alerts.append(f"τ² = {m.tau2:.3g} ≤ 0 : impossible (scores incohérents ou trop arrondis)")
    if not 0 <= m.ybar <= 1:
        alerts.append(f"ȳ = {m.ybar:.4f} hors de [0,1]")
    if m.tau2 > 0 and not abs(m.rho) <= 1:
        alerts.append(f"|ρ_T0| = {abs(m.rho):.3f} > 1 : impossible")
    return alerts


def monte_carlo(C: list[float], stats: list[SubStats], nu: float, digits: int, n: int = 20_000,
                seed: int = 0) -> dict:
    """Propagation de l'arrondi des scores (uniforme ± 0,5·10^−digits) : intervalles à 95 % de ȳ, τ, κ, ρ_T0.

    Les tirages impossibles (τ² ≤ 0 ou |ρ| > 1) sont comptés et exclus des intervalles.
    """
    rng = np.random.default_rng(seed)
    h = 0.5 * 10.0 ** -digits
    draws, bad = [], 0
    for _ in range(n):
        Ci = [c + rng.uniform(-h, h) for c in C]
        m = solve_exact(Ci, stats, nu)
        if m.tau2 <= 0 or not abs(m.rho) <= 1:
            bad += 1
            continue
        draws.append((m.ybar, m.tau, m.kappa, m.rho))
    out = {"n": n, "rejected": bad, "half_width_rounding": h}
    if draws:
        d = np.array(draws)
        for j, k in enumerate(("ybar", "tau", "kappa", "rho_T0")):
            out[k] = [float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 50)),
                      float(np.percentile(d[:, j], 97.5))]
    return out


def calibrated(u: np.ndarray, ybar: float, tau: float, sign: float = 1.0) -> np.ndarray:
    """p = ȳ + sign·τ·(u − ū)/σ_u : moyenne et écart-type de la cible (optimum du CCC pour un candidat)."""
    u = np.asarray(u, np.float64)
    uc = u - u.mean()
    return ybar + np.sign(sign) * tau * uc / uc.std()


def measure_candidate(C_j: float, st: SubStats, m: Moments) -> dict:
    """κ_j et ρ_j d'un candidat soumis calé (statistiques exactes du fichier ; β_j relatif à u_j)."""
    kappa = C_j * (m.tau2 + st.var + (m.ybar - st.mean) ** 2) / (2 * st.beta)
    return {"kappa": float(kappa), "C": float(C_j), "beta": st.beta, "file_mean": st.mean, "file_var": st.var}


def blend_weights(U: np.ndarray, kappa: np.ndarray, tau: float | None = None, eps: float = 0.0,
                  cond_max: float = 1e6) -> dict:
    """w* = Σ⁻¹κ (Σ = covariances des candidats centrés, sur le test) ; régularisation Σ + εI si mal conditionnée.

    Renvoie les poids, le conditionnement, ε utilisé et, si τ est donné, le CCC attendu après ré-étirement
    √(κᵀΣ⁻¹κ)/τ (= corrélation de la combinaison avec y).
    """
    U = np.asarray(U, np.float64)
    Uc = U - U.mean(0)
    S = Uc.T @ Uc / len(Uc)
    kappa = np.asarray(kappa, np.float64)
    cond = float(np.linalg.cond(S))
    if eps == 0.0 and cond > cond_max:
        eps = float(np.trace(S) / len(S) * 1e-3)
    Sr = S + eps * np.eye(len(S))
    w = np.linalg.solve(Sr, kappa)
    q = float(kappa @ w)
    out = {"weights": w.tolist(), "cond_sigma": cond, "eps": eps, "kappa_Sinv_kappa": q,
           "sd_combination": float(np.sqrt(w @ S @ w))}
    if tau:
        out["ccc_expected"] = float(np.sqrt(q) / tau) if q > 0 else float("nan")
    return out


def blend_predict(U: np.ndarray, w: np.ndarray, ybar: float, tau: float) -> np.ndarray:
    """p = ȳ + τ·(Σ_j w_j u_j)/√(wᵀΣw) : la combinaison ré-étirée à la moyenne et à l'écart-type de la cible."""
    Uc = np.asarray(U, np.float64) - np.asarray(U, np.float64).mean(0)
    z = Uc @ np.asarray(w, np.float64)
    return ybar + tau * z / z.std()


def affine(u: np.ndarray, m: float, lam: float, u_ref_mean: float | None = None) -> np.ndarray:
    """p = m + λ·(u − ū) ; ū = moyenne de référence (par défaut celle de u lui-même)."""
    u = np.asarray(u, np.float64)
    ref = u.mean() if u_ref_mean is None else u_ref_mean
    return m + lam * (u - ref)

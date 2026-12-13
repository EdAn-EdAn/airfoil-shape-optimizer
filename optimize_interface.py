"""
optimize_interface.py

Sanitized Genetic Algorithm Airfoil Inverse Design Interface.
Optimizes 12 CST parameters (Au_0..5, Al_0..5) and Angle of Attack (AoA)
to maximize aerodynamic efficiency (Cl / Cd) at a target Reynolds number.
"""

import math
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

DEFAULT_VELOCITY = 4.0  # m/s
DEFAULT_CHORD = 1.0  # m
AIR_KINEMATIC_VISCOSITY = 1.5e-5  # m^2/s at sea level

N_AU = 6
N_AL = 6
N_GENES = N_AU + N_AL + 1  # 12 CST weights + AoA

AU_BOUNDS = [[0.055, 0.460]] * N_AU
AL_BOUNDS = [[-0.040, 0.350]] * N_AL
AOA_BOUNDS = [-6.0, 10.0]
BOUNDS = np.array(AU_BOUNDS + AL_BOUNDS + [AOA_BOUNDS], dtype=float)

FEATURE_COLS: List[str] = [
    "Au_0", "Au_1", "Au_2", "Au_3", "Au_4", "Au_5",
    "Al_0", "Al_1", "Al_2", "Al_3", "Al_4", "Al_5",
    "Re", "AoA", "sin_AoA", "cos_AoA", "Re_AoA",
]


def cst_airfoil(
    au: np.ndarray, al: np.ndarray, n_points: int = 120
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate airfoil coordinates using Class-Shape Transformation (CST)."""
    beta = np.linspace(0.0, np.pi, n_points)
    x = 0.5 * (1.0 - np.cos(beta))
    class_fn = (x ** 0.5) * ((1.0 - x) ** 1.0)

    yu = np.zeros_like(x)
    for i, coeff in enumerate(au):
        bernstein = math.comb(len(au) - 1, i) * (x ** i) * ((1.0 - x) ** (len(au) - 1 - i))
        yu += coeff * bernstein
    yu = class_fn * yu

    yl = np.zeros_like(x)
    for i, coeff in enumerate(al):
        bernstein = math.comb(len(al) - 1, i) * (x ** i) * ((1.0 - x) ** (len(al) - 1 - i))
        yl += coeff * bernstein
    yl = -class_fn * yl

    return x, yu, x, yl


def calculate_thickness_camber(
    yu: np.ndarray, yl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute local thickness and camber distributions along the chord."""
    return yu - yl, 0.5 * (yu + yl)


def geometry_penalty(candidate: np.ndarray) -> float:
    """Penalize unphysical, self-intersecting, or invalid airfoil geometries."""
    au = candidate[:N_AU]
    al = candidate[N_AU : N_AU + N_AL]
    penalty = 0.0

    if np.any(candidate < BOUNDS[:, 0]) or np.any(candidate > BOUNDS[:, 1]):
        penalty += 20.0

    x, yu, _, yl = cst_airfoil(au, al, n_points=60)
    thickness, _ = calculate_thickness_camber(yu, yl)

    min_thick = float(np.min(thickness))
    if min_thick < 0.0:
        penalty += 100.0 * abs(min_thick) + 50.0
    elif min_thick < 0.005:
        penalty += 10.0 * (0.005 - min_thick)

    max_thick = float(np.max(thickness))
    if max_thick < 0.06:
        penalty += 15.0 * (0.06 - max_thick)
    elif max_thick > 0.24:
        penalty += 15.0 * (max_thick - 0.24)

    x_max_t = float(x[int(np.argmax(thickness))])
    if x_max_t < 0.15 or x_max_t > 0.55:
        penalty += 5.0

    te_gap = abs(float(yu[-1] - yl[-1]))
    if te_gap > 0.008:
        penalty += 5.0 * te_gap

    return penalty


def build_feature_dataframe(candidate: np.ndarray, re_value: float) -> pd.DataFrame:
    """Construct the 17-feature DataFrame expected by the surrogate model."""
    au = candidate[:N_AU]
    al = candidate[N_AU : N_AU + N_AL]
    aoa = float(candidate[-1])
    aoa_rad = float(np.radians(aoa))

    row: Dict[str, float] = {f"Au_{i}": float(au[i]) for i in range(N_AU)}
    row.update({f"Al_{i}": float(al[i]) for i in range(N_AL)})
    row["Re"] = float(re_value)
    row["AoA"] = aoa
    row["sin_AoA"] = float(np.sin(aoa_rad))
    row["cos_AoA"] = float(np.cos(aoa_rad))
    row["Re_AoA"] = float(np.log10(re_value) * aoa)
    return pd.DataFrame([row])[FEATURE_COLS]


def evaluate_fitness(
    candidate: np.ndarray,
    re_value: float,
    predict_fn: Callable[[pd.DataFrame], Tuple[np.ndarray, float]],
    w_unc: float = 0.2,
    w_geom: float = 30.0,
) -> float:
    """Minimize -Cl/Cd + w_geom * geometry_penalty + w_unc * uncertainty."""
    geom_pen = geometry_penalty(candidate)
    if geom_pen > 15.0:
        return 1e5 + geom_pen * 100.0

    X_df = build_feature_dataframe(candidate, re_value)
    preds, uncert = predict_fn(X_df)
    cl_pred, cd_pred = float(preds[0]), float(preds[1])

    if cd_pred <= 0.003 or np.isnan(cl_pred) or np.isnan(cd_pred):
        return 1e5
    if cl_pred <= 0.1 or cl_pred > 2.5:
        return 1e5

    cl_cd = cl_pred / cd_pred
    if cl_cd > 160.0:
        return 1e5

    return -cl_cd + (w_geom * geom_pen) + (w_unc * uncert)


def run_genetic_algorithm(
    re_value: float,
    predict_fn: Callable[[pd.DataFrame], Tuple[np.ndarray, float]],
    pop_size: int = 60,
    generations: int = 50,
    k_tourn: int = 4,
    elitism: int = 4,
    mut_prob: float = 0.25,
    mut_scale: float = 0.04,
    seed: int = 42,
) -> Tuple[np.ndarray, List[float]]:
    """Evolve optimal CST weights and AoA via tournament selection and BLX-alpha."""
    rng = np.random.default_rng(seed)
    population = []
    for _ in range(pop_size):
        ind = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1])
        if rng.random() < 0.4:
            ind[:N_AU] = rng.uniform(0.12, 0.25, N_AU)
            ind[N_AU : N_AU + N_AL] = rng.uniform(0.04, 0.18, N_AL)
            ind[-1] = rng.uniform(2.0, 6.0)
        population.append(ind)
    pop_arr = np.array(population)

    fitnesses = np.array([evaluate_fitness(ind, re_value, predict_fn) for ind in pop_arr])
    convergence = [float(np.min(fitnesses))]

    for _ in range(generations):
        new_pop: List[np.ndarray] = [
            pop_arr[idx].copy() for idx in np.argsort(fitnesses)[:elitism]
        ]
        while len(new_pop) < pop_size:
            p1 = pop_arr[rng.choice(pop_size, k_tourn, replace=False)[np.argmin(fitnesses[rng.choice(pop_size, k_tourn, replace=False)])]]
            cand_p2 = rng.choice(pop_size, k_tourn, replace=False)
            p2 = pop_arr[cand_p2[np.argmin(fitnesses[cand_p2])]]

            gamma = (1.0 + 2.0 * 0.3) * rng.random(N_GENES) - 0.3
            c1 = (1.0 - gamma) * p1 + gamma * p2
            c2 = gamma * p1 + (1.0 - gamma) * p2

            for child in (c1, c2):
                for g in range(N_GENES):
                    if rng.random() < mut_prob:
                        child[g] += rng.normal(0.0, mut_scale * (BOUNDS[g, 1] - BOUNDS[g, 0]))
                new_pop.append(np.clip(child, BOUNDS[:, 0], BOUNDS[:, 1]))
                if len(new_pop) >= pop_size:
                    break

        pop_arr = np.array(new_pop)
        fitnesses = np.array([evaluate_fitness(ind, re_value, predict_fn) for ind in pop_arr])
        convergence.append(float(np.min(fitnesses)))

    return pop_arr[int(np.argmin(fitnesses))], convergence


def export_airfoil_qblade(
    x_u: np.ndarray,
    y_u: np.ndarray,
    x_l: np.ndarray,
    y_l: np.ndarray,
    filename: str,
    airfoil_name: str = "OPTIMIZED_AIRFOIL",
) -> str:
    """Export airfoil coordinates in Selig/XFOIL .dat format for QBlade."""
    u_idx = np.argsort(x_u)[::-1]
    l_idx = np.argsort(x_l)
    x_full = np.concatenate([x_u[u_idx], x_l[l_idx][1:]])
    y_full = np.concatenate([y_u[u_idx], y_l[l_idx][1:]])

    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"{airfoil_name}\n")
        for xv, yv in zip(x_full, y_full):
            f.write(f"  {xv:10.6f}   {yv:10.6f}\n")
    return filename

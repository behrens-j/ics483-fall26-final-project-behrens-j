"""
geometry.py
Pure NumPy/SciPy math from ICS 483 Assignment 4 + DSM helpers.
"""

import numpy as np
import scipy.optimize
from scipy.linalg import rq
from scipy.signal import convolve2d
from scipy.interpolate import griddata


# =====================================================================
# ASSIGNMENT 4 CLASS FUNCTIONS (Exact Course Implementations)
# =====================================================================

def _singularize(F):
    U, S, Vt = np.linalg.svd(F)
    S[-1] = 0.0
    return U @ np.diag(S) @ Vt


def _objective_F(f, pts1, pts2):
    F = _singularize(f.reshape(3, 3))
    n = pts1.shape[0]
    h1 = np.hstack([pts1, np.ones((n, 1))])
    h2 = np.hstack([pts2, np.ones((n, 1))])
    Fp1 = F @ h1.T
    FTp2 = F.T @ h2.T
    err = 0.0
    for fp1, fp2, hp2 in zip(Fp1.T, FTp2.T, h2):
        err += (hp2 @ fp1) ** 2 * (
            1.0 / (fp1[0]**2 + fp1[1]**2 + 1e-12)
            + 1.0 / (fp2[0]**2 + fp2[1]**2 + 1e-12)
        )
    return err


def eight_point(pts1, pts2, M):
    """Normalized 8-point algorithm (Assignment 4, Section 2.1)."""
    pts1_norm = pts1 / M
    pts2_norm = pts2 / M
    T = np.diag([1.0 / M, 1.0 / M, 1.0])

    x1, y1 = pts1_norm[:, 0], pts1_norm[:, 1]
    x2, y2 = pts2_norm[:, 0], pts2_norm[:, 1]
    A = np.column_stack([
        x2 * x1, x2 * y1, x2,
        y2 * x1, y2 * y1, y2,
        x1,      y1,      np.ones(len(pts1)),
    ])

    _, _, Vt = np.linalg.svd(A)
    F = _singularize(Vt[-1].reshape(3, 3))

    f_opt = scipy.optimize.fmin_powell(
        lambda x: _objective_F(x, pts1_norm, pts2_norm),
        F.reshape(-1), maxiter=100000, maxfun=10000, disp=False
    )
    F = _singularize(f_opt.reshape(3, 3))
    return T.T @ F @ T


def essential_matrix(F, K1, K2):
    """Essential Matrix E = K2^T F K1 (Assignment 4, Section 2.3)."""
    return K2.T @ F @ K1


def decompose_essential_matrix(E):
    """Extracts the 4 candidate (R, t) poses from E (Lecture 18, Slide 61)."""
    U, S, Vt = np.linalg.svd(E)
    m = S[:2].mean()
    U, _, Vt = np.linalg.svd(U @ np.diag([m, m, 0.0]) @ Vt)

    if np.linalg.det(U) < 0: U[:, -1] *= -1
    if np.linalg.det(Vt) < 0: Vt[-1, :] *= -1

    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
    R1, R2 = U @ W @ Vt, U @ W.T @ Vt
    if np.linalg.det(R1) < 0: R1 = -R1
    if np.linalg.det(R2) < 0: R2 = -R2

    t_vec = U[:, 2].reshape(3, 1)
    return [(R1, t_vec), (R1, -t_vec), (R2, t_vec), (R2, -t_vec)]


def triangulate(P1, pts1, P2, pts2):
    """DLT triangulation via x x PX = 0 and SVD (Assignment 4, Section 2.4)."""
    pts3d = np.zeros((len(pts1), 3), dtype=np.float64)
    for i in range(len(pts1)):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]
        A = np.array([
            y1 * P1[2] - P1[1],
            P1[0] - x1 * P1[2],
            y2 * P2[2] - P2[1],
            P2[0] - x2 * P2[2],
        ], dtype=np.float64)
        _, _, Vt = np.linalg.svd(A)
        X_hom = Vt[-1]
        pts3d[i] = X_hom[:3] / (X_hom[3] + 1e-12)
    return pts3d


def rectify_pair(K1, K2, R1, R2, t1, t2):
    """Stereo rectification homographies M1, M2 (Assignment 4, Section 3.1)."""
    t1, t2 = t1.reshape(3, 1), t2.reshape(3, 1)
    c1 = -np.linalg.inv(K1 @ R1) @ (K1 @ t1)
    c2 = -np.linalg.inv(K2 @ R2) @ (K2 @ t2)

    r1 = (c1 - c2).ravel(); r1 /= np.linalg.norm(r1)
    r2 = np.cross(R1[2, :], r1); r2 /= np.linalg.norm(r2)
    r3 = np.cross(r2, r1); r3 /= np.linalg.norm(r3)

    R_tilde = np.vstack([r1, r2, r3])
    K1p, K2p = K2.copy(), K2.copy()
    t1p, t2p = -R_tilde @ c1, -R_tilde @ c2
    M1 = (K1p @ R_tilde) @ np.linalg.inv(K1 @ R1)
    M2 = (K2p @ R_tilde) @ np.linalg.inv(K2 @ R2)
    return M1, M2, K1p, K2p, R_tilde, R_tilde, t1p, t2p


def get_disparity(im1, im2, max_disp, win_size):
    """1D windowed SSD disparity map (Assignment 4, Section 3.2)."""
    im1_f, im2_f = im1.astype(np.float64), im2.astype(np.float64)
    kernel = np.ones((win_size, win_size), dtype=np.float64)
    cost_vol = np.zeros((*im1.shape, max_disp + 1), dtype=np.float64)

    for d in range(max_disp + 1):
        im2_shift = np.zeros_like(im2_f)
        im2_shift[:, d:] = im2_f[:, :-d] if d > 0 else im2_f
        cost_vol[:, :, d] = convolve2d((im1_f - im2_shift) ** 2, kernel, mode="same", boundary="symm")
    return np.argmin(cost_vol, axis=2)


def get_depth(dispM, K1, K2, R1, R2, t1, t2):
    """Depth map Z = b * f / d (Assignment 4, Section 3.3)."""
    c1 = -np.linalg.inv(K1 @ R1) @ (K1 @ t1.reshape(3, 1))
    c2 = -np.linalg.inv(K2 @ R2) @ (K2 @ t2.reshape(3, 1))
    b, f = np.linalg.norm(c1 - c2), K1[0, 0]

    depthM = np.zeros_like(dispM, dtype=np.float64)
    valid = dispM > 0
    depthM[valid] = (b * f) / dispM[valid]
    return depthM


def estimate_pose(x, X):
    """DLT camera matrix P from 2D-3D matches (Assignment 4, Section 4.1)."""
    A = np.zeros((2 * len(x), 12), dtype=np.float64)
    for i in range(len(x)):
        u, v = x[i]
        Xw, Yw, Zw = X[i]
        A[2 * i]     = [Xw, Yw, Zw, 1, 0, 0, 0, 0, -u * Xw, -u * Yw, -u * Zw, -u]
        A[2 * i + 1] = [0, 0, 0, 0, Xw, Yw, Zw, 1, -v * Xw, -v * Yw, -v * Zw, -v]
    _, _, Vt = np.linalg.svd(A)
    return Vt[-1].reshape(3, 4)


def estimate_params(P):
    """Decomposes P -> (K, R, t) via SVD + RQ (Assignment 4, Section 4.2)."""
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    _, _, Vt = np.linalg.svd(P)
    c = (Vt[-1, :3] / (Vt[-1, 3] + 1e-12)).reshape(3, 1)

    K, R = rq(P[:, :3])
    T = np.diag(np.sign(np.diag(K)))
    K, R = K @ T, T @ R
    return K, R, -R @ c


# =====================================================================
# EVALUATION & DSM HELPERS (Phases 4–6)
# =====================================================================

def epipolar_error(F, pts1, pts2):
    """Symmetric pixel distance to epipolar lines l' = Fx and l = F^T x'."""
    p1 = np.hstack([pts1, np.ones((len(pts1), 1))])
    p2 = np.hstack([pts2, np.ones((len(pts2), 1))])
    l2, l1 = (F @ p1.T).T, (F.T @ p2.T).T
    num = np.abs(np.sum(p2 * l2, axis=1))
    d2 = num / (np.sqrt(l2[:, 0]**2 + l2[:, 1]**2) + 1e-12)
    d1 = num / (np.sqrt(l1[:, 0]**2 + l1[:, 1]**2) + 1e-12)
    return 0.5 * (d1 + d2)


def compute_reprojection_error(P, pts_3d, pts_2d):
    """Returns per-point Euclidean reprojection error (px) and RMSE."""
    proj_hom = (P @ np.hstack([pts_3d, np.ones((len(pts_3d), 1))]).T).T
    proj_2d = proj_hom[:, :2] / (proj_hom[:, 2:3] + 1e-12)
    errors = np.linalg.norm(proj_2d - pts_2d, axis=1)
    return errors, float(np.sqrt(np.mean(errors ** 2)))


def filter_point_cloud(pts_3d, low_pct=2, high_pct=98):
    """Removes extreme X, Y, Z outliers using percentile trimming."""
    mask = np.ones(len(pts_3d), dtype=bool)
    for axis in range(3):
        lo, hi = np.percentile(pts_3d[:, axis], [low_pct, high_pct])
        mask &= (pts_3d[:, axis] >= lo) & (pts_3d[:, axis] <= hi)
    return pts_3d[mask]


def align_ground_plane(pts_3d):
    """Centers cloud and aligns ground normal with +Z (up) via SVD."""
    centered = pts_3d - np.mean(pts_3d, axis=0)
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    aligned = centered @ Vt.T
    if np.dot(Vt[2], np.array([0.0, 0.0, -1.0])) < 0:
        aligned[:, 2] *= -1.0
    aligned[:, 2] -= np.min(aligned[:, 2])
    return aligned


def interpolate_to_grid(pts_aligned, grid_res=200, max_points=30000):
    """Interpolates scattered 3D points onto a regular 2D (X, Y) DSM grid."""
    if len(pts_aligned) > max_points:
        idx = np.random.default_rng(42).choice(len(pts_aligned), size=max_points, replace=False)
        pts_aligned = pts_aligned[idx]

    x, y, z = pts_aligned[:, 0], pts_aligned[:, 1], pts_aligned[:, 2]
    gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), grid_res),
                         np.linspace(y.min(), y.max(), grid_res))
    return gx, gy, griddata((x, y), z, (gx, gy), method="linear")
import numpy as np
from constants import *
from config import DERIVED_DIR, BASIC_DIR


def dg_xyz_to_q_new_dg_only(
    dg_xyz,              # (I, 3, 3):   ∂g_{ab}/∂x_i   (Cartesian first derivatives)
    L,                   # (I, M):      recovered mass-weighted, orthonormal eigenvectors (dimensionless)
    masses_amu_atoms,    # (N_atoms,):  per-atom masses in amu (same atom order as rows of L are grouped)
    freq_cm,             # (M,):        spectroscopic frequencies (cm^-1), first n_zero_modes are zero modes
    *,
    n_zero_modes=6       # keep first n modes as zero-frequency → zero their contributions
):
    """
    Transform Cartesian derivatives of g to *dimensionless* normal-mode derivatives.

    Constants expected in the module namespace:
      PROTON_MASS_AU : float   # amu -> a.u. mass conversion (as per your codebase)
      CM_TO_AU       : float   # cm^-1 -> a.u. angular frequency

    Math (units explicit):
      E_{i m} = ∂x_i/∂q_m = L_{i m} / sqrt(m_i * ω_m),       with m_i in a.u. mass, ω_m in a.u.
      dg_q[m, a, b]    = Σ_i    E_{i m}           * dg_xyz[i, a, b]

    Returns
    -------
    dg_q  : (M, 3, 3)     first derivatives w.r.t. dimensionless normal coordinate q
    """
    # ---- Cast & basic shape checks
    dg_xyz = np.asarray(dg_xyz, dtype=float)
    L = np.asarray(L, dtype=float)
    freq_cm = np.asarray(freq_cm, dtype=float)
    masses_amu_atoms = np.asarray(masses_amu_atoms, dtype=float)

    I, M = L.shape
    if dg_xyz.shape != (I, 3, 3):
        raise ValueError(f"dg_xyz must have shape ({I}, 3, 3); got {dg_xyz.shape}")
    if freq_cm.shape != (M,):
        raise ValueError(f"freq_cm must have shape ({M},); got {freq_cm.shape}")
    if I % 3 != 0 or masses_amu_atoms.size != I // 3:
        raise ValueError("masses_amu_atoms must be length I/3 (per atom), matching rows grouped as x,y,z per atom.")
    if not (0 <= n_zero_modes <= M):
        raise ValueError("n_zero_modes must be within [0, M].")

    # ---- Build per-coordinate masses (a.u.) and frequencies (a.u.)
    m_per_coord = np.repeat(masses_amu_atoms, 3) * PROTON_MASS_AU   # (I,)
    omega = freq_cm * CM_TO_AU                                      # (M,)

    inv_sqrt_m = 1.0 / np.sqrt(m_per_coord)                         # (I,)
    inv_sqrt_omega = np.zeros_like(omega)
    if n_zero_modes < M:
        inv_sqrt_omega[n_zero_modes:] = 1.0 / np.sqrt(omega[n_zero_modes:])

    # ---- Jacobian E_{i m} = L_{i m} / sqrt(m_i * ω_m); zero columns 0..n_zero_modes-1
    E = (L * inv_sqrt_m[:, None]) * inv_sqrt_omega[None, :]         # (I, M)

    # ---- Transform first derivatives: dg_q[m,a,b] = Σ_i E[i,m] * dg_xyz[i,a,b]
    dg_q = np.einsum('im,iab->mab', E, dg_xyz, optimize=True)       # (M, 3, 3)

    return dg_q


def dg_xyz_to_q_new(
    dg_xyz,              # (I, 3, 3):   ∂g_{ab}/∂x_i   (Cartesian first derivatives)
    d2g_xyz,             # (I, I, 3, 3):∂²g_{ab}/(∂x_i ∂x_j) (Cartesian second derivatives), symmetric in i↔j
    L,                   # (I, M):      recovered mass-weighted, orthonormal eigenvectors (dimensionless)
    masses_amu_atoms,    # (N_atoms,):  per-atom masses in amu (same atom order as rows of L are grouped)
    freq_cm,             # (M,):        spectroscopic frequencies (cm^-1), first n_zero_modes are zero modes
    *,
    n_zero_modes=6       # keep first n modes as zero-frequency → zero their contributions
):
    """
    Transform Cartesian derivatives of g to *dimensionless* normal-mode derivatives.

    Constants expected in the module namespace:
      PROTON_MASS_AU : float   # amu -> a.u. mass conversion (as per your codebase)
      CM_TO_AU       : float   # cm^-1 -> a.u. angular frequency

    Math (units explicit):
      E_{i m} = ∂x_i/∂q_m = L_{i m} / sqrt(m_i * ω_m),       with m_i in a.u. mass, ω_m in a.u.
      dg_q[m, a, b]    = Σ_i    E_{i m}           * dg_xyz[i, a, b]
      d2g_q[m, n, a, b]= Σ_{i,j}E_{i m} E_{j n} * d2g_xyz[i, j, a, b]

    Returns
    -------
    dg_q  : (M, 3, 3)     first derivatives w.r.t. dimensionless normal coordinate q
    d2g_q : (M, M, 3, 3)  second derivatives w.r.t. q; first n_zero_modes rows/cols are zero
    """
    # ---- Cast & basic shape checks
    dg_xyz = np.asarray(dg_xyz, dtype=float)
    d2g_xyz = np.asarray(d2g_xyz, dtype=float)
    L = np.asarray(L, dtype=float)
    freq_cm = np.asarray(freq_cm, dtype=float)
    masses_amu_atoms = np.asarray(masses_amu_atoms, dtype=float)

    I, M = L.shape
    if dg_xyz.shape != (I, 3, 3):
        raise ValueError(f"dg_xyz must have shape ({I}, 3, 3); got {dg_xyz.shape}")
    if d2g_xyz.shape != (I, I, 3, 3):
        raise ValueError(f"d2g_xyz must have shape ({I}, {I}, 3, 3); got {d2g_xyz.shape}")
    if freq_cm.shape != (M,):
        raise ValueError(f"freq_cm must have shape ({M},); got {freq_cm.shape}")
    if I % 3 != 0 or masses_amu_atoms.size != I // 3:
        raise ValueError("masses_amu_atoms must be length I/3 (per atom), matching rows grouped as x,y,z per atom.")
    if not (0 <= n_zero_modes <= M):
        raise ValueError("n_zero_modes must be within [0, M].")

    # ---- Build per-coordinate masses (a.u.) and frequencies (a.u.)
    m_per_coord = np.repeat(masses_amu_atoms, 3) * PROTON_MASS_AU   # (I,)
    omega = freq_cm * CM_TO_AU                                 # (M,)

    inv_sqrt_m = 1.0 / np.sqrt(m_per_coord)                      # (I,)
    inv_sqrt_omega = np.zeros_like(omega)
    if n_zero_modes < M:
        inv_sqrt_omega[n_zero_modes:] = 1.0 / np.sqrt(omega[n_zero_modes:])

    # ---- Jacobian E_{i m} = L_{i m} / sqrt(m_i * ω_m); zero columns 0..n_zero_modes-1
    E = (L * inv_sqrt_m[:, None]) * inv_sqrt_omega[None, :]          # (I, M)

    # ---- Transform derivatives
    # First derivatives: dg_q[m,a,b] = Σ_i E[i,m] * dg_xyz[i,a,b]
    dg_q = np.einsum('im,iab->mab', E, dg_xyz, optimize=True)        # (M, 3, 3)

    # Second derivatives: d2g_q[m,n,a,b] = Σ_{i,j} E[i,m] E[j,n] d2g_xyz[i,j,a,b]
    d2g_q = np.einsum('im,jn,ijab->mnab', E, E, d2g_xyz, optimize=True)  # (M, M, 3, 3)

    return dg_q, d2g_q


def get_from_hess_freq_and_L_matrix(
    mass_scaled_hess,
    *,
    ortho_tol=1e-10,
):
    """
    Diagonalize a mass-scaled (mass-weighted) Hessian and verify orthonormality of eigenvectors.

    Parameters
    ----------
    mass_scaled_hess : (I, I) ndarray
        Real symmetric mass-scaled Hessian (M^{-1/2} h M^{-1/2}).
    ortho_tol : float, default 1e-10
        Tolerance on ||eigenvectors^T eigenvectors - I||_max used to validate orthonormality.

    Returns
    -------
    freq_cm : (I, ) ndarray
        Eigenvalues sorted ascending, with the first six set to exactly 0.0 (zero modes).
    L_matrix : (I, I) ndarray
        Corresponding eigenvectors (columns).
    """
    h = np.array(mass_scaled_hess, dtype=float, copy=True)

    eigenvalues, eigenvectors = np.linalg.eigh(h)

    # Sort ascending by eigenvalue
    idx = np.argsort(eigenvalues)
    values_sorted = eigenvalues[idx]
    vectors_sorted = eigenvectors[:, idx]

    # Orthonormality check: eigenvectors^T eigenvectors should be I
    ortho_check = vectors_sorted.T @ vectors_sorted
    ortho_err = np.max(np.abs(ortho_check - np.eye(ortho_check.shape[0])))

    if ortho_err > ortho_tol:
        # Raise with a clear, actionable message
        raise ValueError(
            f"Eigenvector matrix failed orthonormality check: "
            f"max|eigenvectors^T eigenvectors - I| = {ortho_err:.3e} > tol={ortho_tol:.1e}. "
            "This usually indicates a non-symmetric input or severe numerical issues."
        )

    # Set the first six eigenvalues explicitly to zero (keep eigenvectors intact)
    if values_sorted.shape[0] >= 6:
        values_sorted_vib_only = values_sorted.copy()
        values_sorted_vib_only[:6] = 0.0
    else:
        # fewer than 6 DOFs — just pass through
        values_sorted_vib_only = values_sorted

    freq_au = np.sqrt(values_sorted_vib_only)
    freq_cm = freq_au / CM_TO_AU

    # Keep eigenvectors as-is; do NOT zero the first 6 columns.
    # (Zeroing columns would destroy orthonormality and the zero-mode subspace info.)
    L_matrix = vectors_sorted

    return freq_cm, L_matrix


def main():
    # get the first derivatives of g-tensor w.r.t. Cartesian coordinates
    dg_xyz = np.load(DERIVED_DIR / "dg_xyz.npy")

    # Load up the second derivatives w.r.t cartesian coordinates:
    d2g_xyz = np.load(DERIVED_DIR / "d2g_xyz.npy")

    mass_scaled_hess = np.load(BASIC_DIR / "hess_mass_scaled_au.npy")
    freq_cm, L_matrix = get_from_hess_freq_and_L_matrix(mass_scaled_hess)
    mass_amu = np.load(BASIC_DIR / "masses_amu.npy")

    dg_q, d2g_q = dg_xyz_to_q_new(dg_xyz, d2g_xyz, L_matrix, mass_amu, freq_cm)
    # dg_q = dg_xyz_to_q_new_dg_only(dg_xyz, L_matrix, mass_amu, freq_cm)

    np.save(DERIVED_DIR / "dg_q.npy", dg_q)
    np.save(DERIVED_DIR / "d2g_q.npy", d2g_q)

    np.save(DERIVED_DIR / "freq_cm_derived.npy", freq_cm)

    np.save(DERIVED_DIR / "normal_modes_vectors_unscaled.npy", L_matrix)


if __name__ == "__main__":
    main()

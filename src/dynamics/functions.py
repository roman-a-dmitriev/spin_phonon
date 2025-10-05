import numpy as np
from constants import *
from default_parameters import *
from qutip import n_thermal


def get_couplings_first_order(Bfield, dg_q):
    """Compute first-order couplings.
    dg_q shape: (modes, 3, 3); contracts last axis with B = (0,0,Bfield)."""
    Bvector = np.array([0.0, 0.0, float(Bfield)])
    return 0.5 * ALPHA * np.tensordot(dg_q, Bvector, axes=(2, 0))


def get_couplings_second_order(Bfield, d2g_q):
    """Compute second-order g-tensor couplings.
    d2g_q shape: (Np, Np, 3, 3); contracts last axis with B = (0,0,Bfield)."""
    Bvector = np.array([0.0, 0.0, float(Bfield)])
    return 0.5 * ALPHA * np.tensordot(d2g_q, Bvector, axes=(2, 0))


def get_hamiltonian_meV_simplified(gtensor, sigma_vec, Bfield):
    """sigma_vec: list of 3 QuTiP operators [σx, σy, σz]."""
    B = np.array([0.0, 0.0, float(Bfield)])
    g = np.asarray(gtensor)

    # g_tilde_i = (ALPHA/2) * sum_j g_ij * B_j
    g_tilde = 0.5 * ALPHA * (g @ B)  # shape (3,)

    # Explicit linear combo (keeps H as a QuTiP Qobj)
    H = g_tilde[0] * sigma_vec[0] + g_tilde[1] * sigma_vec[1] + g_tilde[2] * sigma_vec[2]

    _, estates = (-H).eigenstates()

    return H.transform(estates)


def get_hamiltonian_meV_correction(freq_meV_no_zeros, d2g_q_no_zeros, sigma_vec, Bfield, T):
    """sigma_vec: list of 3 QuTiP operators [σx, σy, σz]."""
    B = np.array([0.0, 0.0, float(Bfield)])
    H = 0 * sigma_vec[0]
    n = 1 / np.expm1(freq_meV_no_zeros / (kB * T))

    for i in range(len(d2g_q_no_zeros)):
        g2_tilde = 0.25 * ALPHA * (n[i] + 0.5) * (d2g_q_no_zeros[i, i] @ B)  # shape (3,)

        # Explicit linear combo (keeps H as a QuTiP Qobj)
        H += g2_tilde[0] * sigma_vec[0] + g2_tilde[1] * sigma_vec[1] + g2_tilde[2] * sigma_vec[2]

    return H


def get_hamiltonian_meV_correction_fast(freq_meV_no_zeros, d2g_q_no_zeros, sigma_vec, Bfield, T):
    B = np.array([0.0, 0.0, float(Bfield)], dtype=float)
    H = 0 * sigma_vec[0]

    x = freq_meV_no_zeros / (kB * T)
    n = np.where(T > 0, 1.0 / np.expm1(x), 0.0)
    w = n + 0.5  # absolute finite-T shift (includes ZPE)

    # d2g_q_no_zeros assumed (I,I,3,3): keep diagonal blocks
    d2g_diag = np.einsum('iiaj->iaj', d2g_q_no_zeros)   # (I,3,3)
    g2_total = 0.25 * ALPHA * np.einsum('i,iaj,j->a', w, d2g_diag, B)  # (3,)

    H += g2_total[0]*sigma_vec[0] + g2_total[1]*sigma_vec[1] + g2_total[2]*sigma_vec[2]
    return H


def get_hamiltonian_meV_full(gtensor, sigma_vec, Bfield):
    """sigma_vec: list of 3 QuTiP operators [σx, σy, σz]."""
    B = np.array([0.0, 0.0, float(Bfield)])
    g = np.asarray(gtensor)

    # g_tilde_i = (ALPHA/2) * sum_j g_ij * B_j
    g_tilde = 0.5 * ALPHA * (g @ B)  # shape (3,)

    # Explicit linear combo (keeps H as a QuTiP Qobj)
    H = g_tilde[0] * sigma_vec[0] + g_tilde[1] * sigma_vec[1] + g_tilde[2] * sigma_vec[2]

    return H


# def get_spectral_density_second(w, freq_1_meV, freq_2_meV, T, lorentzian_broadening=L_BROADENING_DEFAULT):
#     freq_1 = freq_1_meV / HBAR
#     freq_2 = freq_2_meV / HBAR
#     n_omega_i = 1 / (np.exp(freq_1_meV / (kB * T)) - 1)
#     n_omega_j = 1 / (np.exp(freq_2_meV / (kB * T)) - 1)
#     gamma1 = n_omega_i * n_omega_j * lorentzian(w, freq_1 + freq_2, lorentzian_broadening)
#     gamma2 = (n_omega_i + 1) * (n_omega_j + 1) * lorentzian(w, -freq_1 - freq_2, lorentzian_broadening)
#     gamma3 = n_omega_i * (n_omega_j + 1) * lorentzian(w, freq_1 - freq_2, lorentzian_broadening)
#     gamma4 = (n_omega_i + 1) * n_omega_j * lorentzian(w, freq_2 - freq_1, lorentzian_broadening)
#     if abs(freq_1 - freq_2) < 0.00001:
#         dc = n_omega_i * (n_omega_i + 1.0) * lorentzian(w, 0.0, lorentzian_broadening)
#         plus2 = 0.5 * (n_omega_i + 1.0) ** 2 * lorentzian(w, -2.0 * freq_1, lorentzian_broadening)
#         minus2 = 0.5 * (n_omega_i ** 2) * lorentzian(w, +2.0 * freq_1, lorentzian_broadening)
#         return np.pi * (dc + plus2 + minus2)
#         # return np.pi * 0.5 * (gamma1 + gamma2)
#     else:
#         return np.pi * 0.25 * (gamma1 + gamma2 + gamma3 + gamma4)

def lorentzian(w, w0, sigma):
    return (1.0/np.pi) * (sigma / (sigma ** 2 + (w - w0) ** 2))


# def get_spectral_density_second(w, freq_1_meV, freq_2_meV, T, lorentzian_broadening=L_BROADENING_DEFAULT):
#     freq_1 = freq_1_meV / HBAR
#     freq_2 = freq_2_meV / HBAR
#     n_omega_i = 1 / (np.exp(freq_1_meV / (kB * T)) - 1)
#     n_omega_j = 1 / (np.exp(freq_2_meV / (kB * T)) - 1)
#     gamma1 = n_omega_i * n_omega_j * lorentzian(w, freq_1 + freq_2, lorentzian_broadening)
#     gamma2 = (n_omega_i + 1) * (n_omega_j + 1) * lorentzian(w, -freq_1 - freq_2, lorentzian_broadening)
#     gamma3 = n_omega_i * (n_omega_j + 1) * lorentzian(w, freq_1 - freq_2, lorentzian_broadening)
#     gamma4 = (n_omega_i + 1) * n_omega_j * lorentzian(w, freq_2 - freq_1, lorentzian_broadening)
#     return np.pi * 0.25 * (gamma1 + gamma2 + gamma3 + gamma4)


def get_spectral_density_second(w, freq_1_meV, freq_2_meV, T, lorentzian_broadening=L_BROADENING_DEFAULT):
    freq_1 = freq_1_meV / HBAR
    freq_2 = freq_2_meV / HBAR
    n_omega_i = 1.0 / (np.exp(freq_1_meV / (kB * T)) - 1.0)
    n_omega_j = 1.0 / (np.exp(freq_2_meV / (kB * T)) - 1.0)
    gamma1 = n_omega_i * n_omega_j * lorentzian(w,  freq_1 + freq_2, lorentzian_broadening)
    gamma2 = (n_omega_i + 1.0) * (n_omega_j + 1.0) * lorentzian(w, -(freq_1 + freq_2), lorentzian_broadening)
    gamma3 = n_omega_i * (n_omega_j + 1.0) * lorentzian(w,  freq_1 - freq_2, lorentzian_broadening)
    gamma4 = (n_omega_i + 1.0) * n_omega_j * lorentzian(w,  freq_2 - freq_1, lorentzian_broadening)

    Sd = np.pi * 0.25 * (gamma1 + gamma2 + gamma3 + gamma4)

    # centered diagonal correction (i == j): extra Wick contraction
    if abs(freq_1_meV - freq_2_meV) < 1e-6:
        Sd *= 2.0

    return Sd


def get_spectral_density_first(w, single_frequency, T, sigma=L_BROADENING_DEFAULT):
    w_th = kB * T / HBAR
    wj = single_frequency / HBAR
    nj = n_thermal(wj, w_th)
    spectral_density = np.pi * (
                (nj + 1) * lorentzian(w, wj, sigma) + nj * lorentzian(w, -wj, sigma))
    return spectral_density


def t1_func(x, t1, xinf):
    return (1 - xinf) * np.exp(-x / t1) + xinf


def t2_func(x, t2):
    return np.exp(-x/t2)


def t1_func_classical(x, t1):
    return (1 / 2) * np.exp(-x / t1) + (1 / 2)


def cut_up_to_min_global(x, y, direction='left_to_right'):
    global_min_index = np.argmin(y)
    if direction == 'right_to_left':
        return x[global_min_index:], y[global_min_index:]
    else:
        return x[:global_min_index], y[:global_min_index]


def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

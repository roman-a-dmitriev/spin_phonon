import numpy as np
from constants import *
from default_parameters import *
from config import BASIC_DIR, DERIVED_DIR, LINDBLAD_DIR
from functions import get_couplings_first_order, get_couplings_second_order, get_spectral_density_second


def get_lambda_first_order(freq, T, lambda_broadening, g):
    Lambda = np.zeros((3, 3))
    Lambda0 = np.zeros((3, 3))
    for i in range(len(freq)):
        n_omega = 1 / (np.exp(freq[i] * HBAR / (kB * T)) - 1)
        gamma = 4 * lambda_broadening * (n_omega + 0.5) / (lambda_broadening ** 2 + 4 * freq[i] ** 2)
        Lambda += (1 / HBAR**2) * gamma * np.outer(g[i, :], g[i, :])
        Lambda0 += np.outer(g[i, :], g[i, :])

    projection_vector = np.array([0, 0, 1])[:, np.newaxis]
    # 1/T1 = 2(Λ_xx + Λ_yy) = 2*(trace(Λ) - e_z^T Λ e_z)
    lambda_long = 2.0 * (np.trace(Lambda) - projection_vector.T @ Lambda @ projection_vector)
    # 1/T2 = trace(Λ) = (Λ_xx+Λ_yy) + Λ_zz = 1/(2T1) + Γ_phi
    lambda_trans = np.trace(Lambda)
    return lambda_long.item(), lambda_trans.item(), Lambda0

# n_omega_i = 1 / (np.exp(freq[i] * HBAR / (kB * T)) - 1)
# n_omega_j = 1 / (np.exp(freq[j] * HBAR / (kB * T)) - 1)
# gamma1 = (n_omega_i * n_omega_j * 2 * lambda_broadening /
#           (lambda_broadening ** 2 + 4 * (freq[i] + freq[j]) ** 2))
# gamma2 = ((n_omega_i + 1) * (n_omega_j + 1) * 2 * lambda_broadening /
#           (lambda_broadening ** 2 + 4 * (freq[i] + freq[j]) ** 2))
# gamma3 = (n_omega_i * (n_omega_j + 1) * 2 * lambda_broadening /
#           (lambda_broadening ** 2 + 4 * (freq[i] - freq[j]) ** 2))
# gamma4 = ((n_omega_i + 1) * n_omega_j * 2 * lambda_broadening /
#           (lambda_broadening ** 2 + 4 * (freq[i] - freq[j]) ** 2))
# # if i == j:
# #     gamma = 0.5 * (gamma1 + gamma2)
# # else:
# gamma = 0.25 * (gamma1 + gamma2 + gamma3 + gamma4)


def get_lambda_second_order(freq, T, lambda_broadening, g2):
    Lambda = np.zeros((3, 3))
    Lambda0 = np.zeros((3, 3))
    for i in range(len(freq)):
        # for j in range(1, len(freq)):
        for j in range(i, len(freq)):
            mult = 2.0 if j > i else 1.0
            gamma = get_spectral_density_second(0.0, HBAR * freq[i], HBAR * freq[j], T,
                                                lorentzian_broadening=lambda_broadening)

            Lambda += mult * (1 / HBAR**2) * gamma * np.outer(g2[i, j], g2[i, j])
            Lambda0 += np.outer(g2[i, j], g2[i, j])

    projection_vector = np.array([0, 0, 1])[:, np.newaxis]
    # lambda_long = 2 * np.matmul(projection_vector.T, np.matmul(Lambda, projection_vector))
    # lambda_trans = np.trace(Lambda) - 0.5 * lambda_long
    lambda_long = 2 * (np.trace(Lambda) - np.matmul(projection_vector.T, np.matmul(Lambda, projection_vector)))
    lambda_trans = np.trace(Lambda)
    return lambda_long.item(), lambda_trans.item(), Lambda0


def main():

    # temperature
    temp_list = LINDBLAD_T_RANGE_DEFAULT

    # magnitude of the external magnetic field in Tesla
    Bfield = B_FILED_DEFAULT

    # Define lorentzian broadening for the first and second order results; 2 comes from unit conversion (I forgot tbh)
    lambda_broadening = L_BROADENING_DEFAULT
    lambda_broadening2 = L_BROADENING_DEFAULT

    # lambda_broadening = 4 * L_BROADENING_DEFAULT
    # lambda_broadening2 = 4 * L_BROADENING_DEFAULT

    # frequencies of phonon modes of the full phonon bath
    freq_cm = np.load(BASIC_DIR / "freq_cm.npy")

    # Remove zero frequencies and corresponding zero valued elements of derivatives of g-tensor
    freq_mev = freq_cm[6:] * CM_TO_MEV

    dg_q = np.load(DERIVED_DIR / "dg_q.npy")[6:]
    d2g_q = np.load(DERIVED_DIR / "d2g_q.npy")[6:, 6:]

    # coupling strength between the spin 1/2 system and the  full phonon bath in units of energy (meV)
    g = get_couplings_first_order(Bfield, dg_q)
    g2 = get_couplings_second_order(Bfield, d2g_q)

    # Declare T1, T2 and decoherence tensor arrays
    t1_first = np.zeros(len(temp_list))
    t2_first = np.zeros(len(temp_list))
    t1_second = np.zeros(len(temp_list))
    t2_second = np.zeros(len(temp_list))

    for i in range(len(temp_list)):
        T = temp_list[i]
        t1_first[i], t2_first[i], _ = get_lambda_first_order(freq_mev / HBAR, T, lambda_broadening, g)
        t1_second[i], t2_second[i], _ = get_lambda_second_order(freq_mev / HBAR, T, lambda_broadening2, g2)

    np.save(LINDBLAD_DIR / "t1_first", t1_first)
    np.save(LINDBLAD_DIR / "t2_first", t2_first)

    np.save(LINDBLAD_DIR / "t1_second", t1_second)
    np.save(LINDBLAD_DIR / "t2_second", t2_second)


if __name__ == "__main__":
    main()

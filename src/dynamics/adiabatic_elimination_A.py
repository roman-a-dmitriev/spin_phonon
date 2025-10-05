import numpy as np
from constants import *
from default_parameters import *
from config import LINDBLAD_DIR, ALL_A_DIR


def get_lambda_second_order_A(freq, T, lambda_broadening, d2A_q_MHz, I_nuclear=7/2):
    """
    Hyperfine (A-tensor) second-order contribution to the Redfield kernel (electron T1),
    mirroring your g-tensor function.

    Inputs:
      - freq: angular phonon frequencies [1/s] (same convention as your g-function)
      - T: temperature [K]
      - lambda_broadening: Lorentzian width [1/s]
      - d2A_q_MHz: (I,I,3,3) second derivatives in **MHz** per dimensionless mode coords
      - I_nuclear: nuclear spin (default 7/2 for 51V)

    Returns:
      lambda_long_A, lambda_trans_A, LambdaA0  (same semantics as your g-function)
    """
    I = len(freq)
    LambdaA = np.zeros((3, 3))
    LambdaA0 = np.zeros((3, 3))

    # Prefactor from nuclear trace and S=1/2 matrix elements:
    # C_A = (1/4) * [I(I+1)/3] * (ħ/2)^2
    C_A = 0.25 * (I_nuclear * (I_nuclear + 1) / 3.0)

    for i in range(I):
        for j in range(i, I):
            mult = 2.0 if j > i else 1.0

            n_i = 1.0 / (np.exp(freq[i] * HBAR / (kB * T)) - 1.0)
            n_j = 1.0 / (np.exp(freq[j] * HBAR / (kB * T)) - 1.0)

            gamma1 = (n_i * n_j * 2.0 * lambda_broadening /
                      (lambda_broadening ** 2 + 4.0 * (freq[i] + freq[j]) ** 2))
            gamma2 = ((n_i + 1.0) * (n_j + 1.0) * 2.0 * lambda_broadening /
                      (lambda_broadening ** 2 + 4.0 * (freq[i] + freq[j]) ** 2))
            gamma3 = (n_i * (n_j + 1.0) * 2.0 * lambda_broadening /
                      (lambda_broadening ** 2 + 4.0 * (freq[i] - freq[j]) ** 2))
            gamma4 = ((n_i + 1.0) * n_j * 2.0 * lambda_broadening /
                      (lambda_broadening ** 2 + 4.0 * (freq[i] - freq[j]) ** 2))

            gamma = 0.25 * (gamma1 + gamma2 + gamma3 + gamma4)  # [time]

            # Convert d2A from MHz to meV *before* squaring
            G_meV = d2A_q_MHz[i, j, :, :] * MHZ_TO_MEV   # shape (3,3), in meV

            # Only electron-flip rows (a = x, y) contribute to T1 under our assumptions
            sig_x = np.sum(G_meV[0, :] ** 2)  # Σ_b (d2A_{x b})^2 in meV^2
            sig_y = np.sum(G_meV[1, :] ** 2)  # Σ_b (d2A_{y b})^2 in meV^2

            # Rate scaling: (C_A / HBAR^2) * gamma has units 1/time; include multiplicity
            scale = mult * (C_A / HBAR ** 2) * gamma
            LambdaA[0, 0] += scale * sig_x
            LambdaA[1, 1] += scale * sig_y

            # Diagnostic accumulator (pure "size" of couplings, no SD or prefactors)
            LambdaA0[0, 0] += sig_x
            LambdaA0[1, 1] += sig_y

    # Project the same way you do for g (longitudinal along z; transverse = trace)
    ez = np.array([0.0, 0.0, 1.0])[:, np.newaxis]
    lambda_long_A = 2.0 * (np.trace(LambdaA) - ez.T @ (LambdaA @ ez))  # 2*(Λ_xx+Λ_yy)
    lambda_trans_A = np.trace(LambdaA)

    return lambda_long_A.item(), lambda_trans_A.item(), LambdaA0


def main():

    # temperature
    temp_list = LINDBLAD_T_RANGE_DEFAULT

    # magnitude of the external magnetic field in Tesla
    Bfield = B_FILED_DEFAULT

    # Define lorentzian broadening for the first and second order results; 2 comes from unit conversion (I forgot tbh)
    # lambda_broadening = 2 * L_BROADENING_DEFAULT
    # lambda_broadening2 = 2 * L_BROADENING_DEFAULT

    lambda_broadening = L_BROADENING_DEFAULT
    lambda_broadening2 = L_BROADENING_DEFAULT

    # frequencies of phonon modes of the full phonon bath
    freq_cm = np.load(ALL_A_DIR / "freq_cm.npy")

    # Remove zero frequencies and corresponding zero valued elements of derivatives of g-tensor
    freq_mev = freq_cm[6:] * CM_TO_MEV

    d2A_q = np.load(ALL_A_DIR / "d2A_q.npy")[6:, 6:]

    # coupling strength between the spin 1/2 system and the  full phonon bath in units of energy (meV)
    A2 = d2A_q

    # Declare T1, T2 and decoherence tensor arrays
    t1_second = np.zeros(len(temp_list))
    t2_second = np.zeros(len(temp_list))

    for i in range(len(temp_list)):
        T = temp_list[i]
        t1_second[i], t2_second[i], _ = get_lambda_second_order_A(freq_mev / HBAR, T, lambda_broadening2, A2)

    np.save(LINDBLAD_DIR / "t1_second_A", t1_second)
    np.save(LINDBLAD_DIR / "t2_second_A", t2_second)


if __name__ == "__main__":
    main()

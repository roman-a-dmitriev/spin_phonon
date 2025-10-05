import numpy as np
from constants import *
from default_parameters import *
from config import BASIC_DIR, DERIVED_DIR, LINDBLAD_DIR
from functions import get_couplings_second_order
from adiabatic_elimination import get_lambda_second_order


def main():

    # temperature
    temp_list = LINDBLAD_T_RANGE_DEFAULT

    # magnitude of the external magnetic field in Tesla
    Bfield = B_FILED_DEFAULT

    # Define lorentzian broadening for the first and second order results; 2 comes from unit conversion (I forgot tbh)
    lambda_broadening2 = 0.188 * np.array([1.0, 5.0, 10, 20, 50])

    # frequencies of phonon modes of the full phonon bath
    freq_cm = np.load(BASIC_DIR / "freq_cm.npy")

    # Remove zero frequencies and corresponding zero valued elements of derivatives of g-tensor
    freq_mev = freq_cm[6:] * CM_TO_MEV

    dg_q = np.load(DERIVED_DIR / "dg_q.npy")[6:]
    d2g_q = np.load(DERIVED_DIR / "d2g_q.npy")[6:, 6:]

    # coupling strength between the spin 1/2 system and the  full phonon bath in units of energy (meV)
    g2 = get_couplings_second_order(Bfield, d2g_q)

    # Declare T1, T2 and decoherence tensor arrays
    t1_vs_broadening = np.zeros((len(lambda_broadening2), len(temp_list)))
    t2_vs_broadening = np.zeros((len(lambda_broadening2), len(temp_list)))

    for k, L_check in enumerate(lambda_broadening2):
        results = [get_lambda_second_order(freq_mev / HBAR, T, L_check, g2)[:2]
                   for T in temp_list]
        t1_vs_broadening[k], t2_vs_broadening[k] = np.transpose(results)

    np.save(LINDBLAD_DIR / "t1_vs_broadening", t1_vs_broadening)
    np.save(LINDBLAD_DIR / "t2_vs_broadening", t2_vs_broadening)


if __name__ == "__main__":
    main()

from qutip import *
import numpy as np
from itertools import product
from scipy.optimize import curve_fit
from constants import *
from config import BASIC_DIR, DERIVED_DIR, REDFIELD_DIR
from default_parameters import *
from functions import (get_couplings_second_order,
                       get_hamiltonian_meV_simplified,
                       get_spectral_density_second,
                       get_hamiltonian_meV_correction,
                       get_hamiltonian_meV_correction_fast,
                       t1_func)


# noinspection SpellCheckingInspection
def get_T1_fs_second_derivative(T, freq, couplings_second_order, time_interval_ps, H):
    # Standard qutip notation for supplied operator e_ops (wich we are not using here, and it will remain balnk), and
    # system bath operators a_ops
    e_ops = []
    a_ops = []

    # Very important accuracy options. Test carefully for your case to confirm convergence and make sure there's no
    # accumulating errors
    options = Options()
    # options.nsteps = 3000
    # options.atol = 1e-7
    # options.rtol = 1e-7

    # Initial density matrix at time zero
    rho_0 = basis(2, 0) * basis(2, 0).dag()

    # Phonon bath operators; has to be functions to work with qutip
    for i in range(len(freq)):
        for j in range(i, len(freq)):
            mult = 2.0 if j > i else 1.0

            def make_x(w, ii=i, jj=j):
                return (1.0 / HBAR**2) * get_spectral_density_second(w, freq[ii], freq[jj], T)

            a_ops.append([mult * (couplings_second_order[i, j][0] * sigmax() +
                                  couplings_second_order[i, j][1] * sigmay() +
                                  couplings_second_order[i, j][2] * sigmaz()), make_x])

    # Redfieled solver
    results = brmesolve(H, rho_0, time_interval_ps, a_ops=a_ops, e_ops=e_ops, options=options)

    # Off-diagonal element defines dephasing
    rho = np.array([results.states[j].full()[0, 0] for j in range(len(time_interval_ps))])

    # The warning in the following line is almost 100% a pycharm - scipy bug
    params, _ = curve_fit(t1_func, time_interval_ps / 1e6, np.abs(rho))
    T1 = params[0]

    return T1


def main():
    time_interval_t1 = TIME_T1_DEFAULT

    Bfield = B_FILED_DEFAULT
    temp_list = REDFIELD_T_RANGE_DEFAULT
    # temp_list = [50, 100, 150]

    gtensor = np.load(BASIC_DIR / "gtensor_unperturbed.npy")
    d2g_q = np.load(DERIVED_DIR / "d2g_q.npy")[6:, 6:]
    freq_cm = np.load(BASIC_DIR / "freq_cm.npy")
    freq_mev = freq_cm[6:] * CM_TO_MEV

    sigma_vec = [sigmax(), sigmay(), sigmaz()]

    g2 = get_couplings_second_order(Bfield, d2g_q)
    H = get_hamiltonian_meV_simplified(gtensor, sigma_vec, Bfield) / HBAR
    # H_renorm = get_hamiltonian_meV_correction(freq_mev, d2g_q, sigma_vec, Bfield, 100)
    # H_renorm_fast = get_hamiltonian_meV_correction(freq_mev, d2g_q, sigma_vec, Bfield, 100)

    t1_vs_T_second_derivative = np.array([get_T1_fs_second_derivative(temp, freq_mev, g2, time_interval_t1, H)
                                          for temp in temp_list])

    np.save(REDFIELD_DIR / "t1_vs_T_second_derivative.npy", t1_vs_T_second_derivative)


if __name__ == "__main__":
    main()

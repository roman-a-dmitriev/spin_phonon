from qutip import *
import numpy as np
from scipy.optimize import curve_fit
from constants import *
from config import BASIC_DIR, DERIVED_DIR, REDFIELD_DIR
from default_parameters import *
from functions import (get_couplings_first_order,
                       get_hamiltonian_meV_simplified,
                       get_spectral_density_first,
                       t1_func)


# noinspection SpellCheckingInspection
def get_t1_fs_first_derivative(T, freq, couplings_first_order, time_interval_ps, H):
    e_ops = []
    a_ops = []

    options = Options()
    options.atol = 1e-8
    options.rtol = 1e-8
    options.nsteps = 5000

    rho_0 = basis(2, 0) * basis(2, 0).dag()

    for i in range(len(freq)):
        def make_x(w, ii=i):
            return get_spectral_density_first(w, freq[ii], T)
        a_ops.append([(couplings_first_order[i, 0] * sigmax() +
                       couplings_first_order[i, 1] * sigmay() +
                       couplings_first_order[i, 2] * sigmaz()), make_x])

    results = brmesolve(H, rho_0, time_interval_ps, a_ops=a_ops, e_ops=e_ops)
    rho = np.array([results.states[j].full()[0, 0] for j in range(len(time_interval_ps))])

    params, _ = curve_fit(t1_func, time_interval_ps / 1e6, np.abs(rho))
    T1 = params[0]

    return T1


def main():
    time_interval_t1 = TIME_T1_DEFAULT

    Bfield = B_FILED_DEFAULT
    temp_list = REDFIELD_T_RANGE_DEFAULT

    gtensor = np.load(BASIC_DIR / "gtensor_unperturbed.npy")
    dg_q = np.load(DERIVED_DIR / "dg_q.npy")[6:]
    freq_cm = np.load(BASIC_DIR / "freq_cm.npy")
    freq_mev = freq_cm[6:] * CM_TO_MEV

    sigma_vec = [sigmax(), sigmay(), sigmaz()]

    g1 = get_couplings_first_order(Bfield, dg_q)
    H = get_hamiltonian_meV_simplified(gtensor, sigma_vec, Bfield)

    t1_vs_T_first_derivative = np.array([get_t1_fs_first_derivative(temp, freq_mev, g1, time_interval_t1, H)
                                         for temp in temp_list])

    np.save(REDFIELD_DIR / "t1_vs_T_first_derivative.npy", t1_vs_T_first_derivative)


if __name__ == "__main__":
    main()

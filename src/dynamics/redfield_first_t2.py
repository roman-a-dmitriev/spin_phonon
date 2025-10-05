from readfiles import *
import sys
import numpy.linalg as LA
import copy
from unit import *
from qutip import *
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

main_prefix = 'pmc'
special_folder = 'test/'
SIG = 0.3

# Defining Units and conversion factors.
h = 6.62607015e-34  # planck's constant in joules second
c = 2.99792458e10  # speed of light in cm per second
e = 1.60217663e-19  # charge of electron in coulombs
hbar = 0.658211951  # in eV-fs or meV-ps or ueV-ns
cm2ev = c*h/e  # conversion factor from 1/cm to eV
cm2mev = cm2ev * 1.e3  # conversion from 1/cm to meV
ev2au = e/4.3597447222071e-18  # conversion from eV to atomic mass units
cm2au = cm2ev * ev2au  # conversion from 1/cm to atomic mass units

kB = 8.617333262e-2  # meV/K, Boltzmann constant


free_e_gyro = 28024.9514242E6  # Hz/T gyromagnetic ratio of an electron.
hz2meV = 4.1357E-12  # 1Hz = 4.1357E-15 eV = 4.1357E-12 meV
free_e_gfactor = 2.00231930437378  # free electron g factor 2.00231930437378
alpha = (free_e_gyro*hz2meV)/free_e_gfactor  # gyromagnetic ratio/gfactor in meV per tesla

# Loading the gtensor for the basic Hamiltonian.
gtensor_fname = './data files/me/gtensor.dat' # loading the gtensor, hyperfine tensor, and ztensor.
sp_fname = './data files/me/spin_phonon.dat'


def gaussian(w, w0, sigma):
    return np.exp(-0.5*((w - w0) / sigma) ** 2)/(sigma * np.sqrt(2 * np.pi))


def lorentzian(w, w0, sigma):
    return (1.0/np.pi) * (sigma / (sigma ** 2 + (w - w0) ** 2))


def spectral_density_quantum(w, hbar_eigenfreq, couplings, T=5.0, sigma=SIG, shape='L'):
    '''
    for full formula see the cell below
    n = n_thermal = pop of harmonic oscillator mode with frequency ‘w’, at the temperature described by ‘w_th’ where 𝜔_th = 𝑘𝐵 𝑇/ℏ
    NOTE: freqs and couplings must be passed in energy units i.e. meV.
    units of S(w) are [(meV)^2 s]

    Note: It requires cij tilde converts it into cij by division with sqrt(hbar/2wj) and then computes the spectral density
    '''
    temp_as_freq = kB * T / hbar
    S = 0
    for j in range(len(hbar_eigenfreq)):
        eigenfreq = hbar_eigenfreq[j] / hbar
        n_phonons = n_thermal(eigenfreq, temp_as_freq)  # average number
        #sigma = 0.1*wj
        if shape=='G':
            S += np.pi*hbar*(couplings[j] ** 2)*((n_phonons + 1) * gaussian(w, eigenfreq, sigma) + n_phonons * gaussian(w, -eigenfreq, sigma))
        else:
            S += np.pi*hbar*(couplings[j] ** 2)*((n_phonons + 1) * lorentzian(w, eigenfreq, sigma) + n_phonons * lorentzian(w, -eigenfreq, sigma))
    return S


def spectral_density_no_sum_no_coefficient(w, single_frequency, T, sigma=SIG):
    w_th = kB * T / hbar  # temperature defined as frequency

    wj = single_frequency / hbar
    nj = n_thermal(wj, w_th)
    spectral_density = np.pi * (
                (nj + 1) * lorentzian(w, wj, sigma) + nj * lorentzian(w, -wj, sigma))
    return spectral_density


def t1_func(x, t1, xinf):
    return (1 - xinf) * np.exp(-x / t1) + xinf


def t2_func(x,t2):
    return np.exp(-x/t2)


def t1_func_classical(x, t1):
    return (1 / 2) * np.exp(-x / t1) + (1 / 2)


def get_hamiltonian(gtensor, sigma_vec, Bfield):
    Bvector = np.zeros(3)
    Bvector[0] = 0
    Bvector[1] = 0
    Bvector[2] = Bfield
    # Defining spin Hamiltonian
    H = None

    # 1) Zeeman interaction
    for i in range(3):
        for j in range(3):
            if H is None:
                H = alpha * gtensor[i][j] *(1/2)* sigma_vec[i] * Bvector[j] # notice this 1/2 here. its because i am using pauli matrices
            else:
                H += alpha * gtensor[i][j] *(1/2)* sigma_vec[i] * Bvector[j]# instead of spin 1/2 matrices

    energies, estates  = (-H).eigenstates()
    H = H.transform(estates)
    return H


def get_hamiltonian2(gtensor, sigma_vec, Bfield):
    Bvector = np.zeros(3)
    Bvector[0] = 0
    Bvector[1] = 0
    Bvector[2] = Bfield
    # Defining spin Hamiltonian
    H = None

    # 1) Zeeman interaction
    for i in range(3):
        for j in range(3):
            if H is None:
                H = alpha * gtensor[i][j] * (1/2) * sigma_vec[i] * Bvector[j] # notice this 1/2 here. its because i am using pauli matrices
            else:
                H += alpha * gtensor[i][j] * (1/2) * sigma_vec[i] * Bvector[j]# instead of spin 1/2 matrices

    return H


def cut_up_to_min_global(x, y, direction='left_to_right'):
    global_min_index = np.argmin(y)
    if direction == 'right_to_left':
        return x[global_min_index:], y[global_min_index:]
    else:
        return x[:global_min_index], y[:global_min_index]


def get_t1(Temp_list, freq, gcoupS, tlist, H):
    t1_list = np.array([])
    t1d_list = np.array([])

    rho0 = basis(2, 0) * basis(2, 0).dag()
    e_ops = []
    rho_list = []
    aops = []
    # specDensityX = []
    # specDensityY = []
    # specDensityZ = []
    options = Options()
    options.nsteps = 5000

    for k in range(len(Temp_list)):
        temp = Temp_list[k]
        aops = []

        for i in range(len(freq)):
            # for i in range(2):
            # specDensityX = lambda w: spectral_density_no_sum(w, freq[0], 2.5, T=temp)
            def make_x(w, i=i):
                # return (gcoupS[i, 0] ** 2)*spectral_density_no_sum_no_coefficient(w, freq[i], T=temp)
                return spectral_density_no_sum_no_coefficient(w, freq[i], T=temp)

            # def make_y(w, i=i):
            #     # return (gcoupS[i, 1] ** 2)*spectral_density_no_sum_no_coefficient(w, freq[i],  T=temp)
            #     return spectral_density_no_sum_no_coefficient(w, freq[i], T=temp)
            #
            # def make_z(w, i=i):
            #     # return (gcoupS[i, 2] ** 2)*spectral_density_no_sum_no_coefficient(w, freq[i],  T=temp)
            #     return spectral_density_no_sum_no_coefficient(w, freq[i], T=temp)

            # specDensityX = lambda w: spectral_density_no_sum(w, freq[0], 4.0 * (1 - i) + 1 * i, T=temp)
            # specDensityY = lambda w: spectral_density_no_sum(w, freq[i], gcoupS[i, 1], T=temp)
            # specDensityZ = lambda w: spectral_density_no_sum(w, freq[i], gcoupS[i, 2], T=temp)

            # aops.append([sigmax(), make_x])
            # aops.append([sigmay(), make_y])
            # aops.append([sigmaz(), make_z])
            aops.append([(gcoupS[i, 0] * sigmax() + gcoupS[i, 1] * sigmay() + gcoupS[i, 2] * sigmaz()), make_x])
            # aops.append([(gcoupS[i, 0] * sigmax() + gcoupS[i, 2] * sigmaz()), make_x])
            # aops.append([gcoupS[i, 1]*sigmay(), make_y])
            # aops.append([gcoupS[i, 1]*sigmay(), make_z])

        results_k = brmesolve(H, rho0, tlist, a_ops=aops, e_ops=e_ops, progress_bar=True)
        rho_list.append(results_k.states)  # saving states for later
        rho11_k = np.array(
            [results_k.states[j].full()[0, 0] for j in range(len(tlist))])  # first element of rho vs time

        f, df = curve_fit(t1_func, tlist / 1e6, np.abs(rho11_k))
        # print('saturation value difference', f[1]-rho11_k[-1])
        t1, t1d = f[0], df[0, 0]
        t1_list = np.append(t1_list, t1)
        t1d_list = np.append(t1d_list, t1d)
        # fit = np.array([t1_func(m, f[0], f[1]) for m in tlist / 1e6])

    return t1_list, t1d_list


def get_gcoupS(Bfield, dgx, freq):
    Bvector = np.zeros(3)
    Bvector[0] = 0
    Bvector[1] = 0
    Bvector[2] = Bfield
    Np = len(freq)
    gcoupS = np.zeros((Np, 3), dtype=float)  # defining a place holder for couplings
    for k in range(Np):
        for j in range(3):
            gcoupS[k, :] += alpha * dgx[k, :, j] * Bvector[j] * (
                    1 / 2)  # only thing missing from here is Pauli matrix. Everything else is contained.
            # therefore, couplings will have units of energy as meV

    # NOTE: this coupling also has the harmonic bath displacement operator contained in it. therefore, it has units of meV.
    return gcoupS


def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def get_t2(Temp_list, freq, gcoupS, tlist_t2, H):
    t2_list = np.array([])
    t2d_list = np.array([])

    rho0 = basis(2, 0) * basis(2, 1).dag()
    e_ops = []
    rho_list = []
    aops = []

    for k in range(len(Temp_list)):
        temp = Temp_list[k]
        aops = []
        for i in range(len(freq)):
            # for i in range(2):
            # specDensityX = lambda w: spectral_density_no_sum(w, freq[0], 2.5, T=temp)
            def make_x(w, i=i):
                # return (gcoupS[i, 0] ** 2)*spectral_density_no_sum_no_coefficient(w, freq[i], T=temp)
                return spectral_density_no_sum_no_coefficient(w, freq[i], T=temp)

            aops.append([(gcoupS[i, 0] * sigmax() + gcoupS[i, 1] * sigmay() + gcoupS[i, 2] * sigmaz()), make_x])


        results_k = brmesolve(H, rho0, tlist_t2, a_ops=aops, e_ops=e_ops, progress_bar=True)
        rho_list.append(results_k.states)  # saving states for later
        rho12_k = np.array(
            [results_k.states[j].full()[0, 1] for j in range(len(tlist_t2))])  # first element of rho vs time
        tlist_cut, rho_cut = cut_up_to_min_global(tlist_t2, np.abs(rho12_k))
        # t2, t2d = curve_fit(t2_func, tlist_cut / 1e6, np.abs(rho_cut))
        t2, t2d = curve_fit(t2_func, tlist_t2 / 1e6, np.abs(rho12_k))
        t2_list = np.append(t2_list, t2)
        t2d_list = np.append(t2d_list, t2d)
    return t2_list, t2d_list

def main():

    gtensor, hfc, zfs = read_g(gtensor_fname)

    eS = jmat(1 / 2)
    sigma_vec = [sigmax(), sigmay(), sigmaz()]
    # Temp_list = np.arange(1, 100, 10)
    Temp_list = [30, 50, 70, 80, 90]
    tlist = np.linspace(1, 10000e6, 10000)  # in ps
    tlist_t2 = np.linspace(1, 10e6, 20000) # in ps

    # Loading the couplings and frequencies
    freq, dgx = get_phonon(sp_fname)

    freq = freq * cm2mev
    Bfield = 1.266

    gcoupS = get_gcoupS(Bfield, dgx, freq)
    # H = get_hamiltonian(gtensor, sigma_vec, Bfield)
    H = get_hamiltonian2(gtensor, sigma_vec, Bfield)

    t2_list, _ = get_t2(Temp_list, freq, gcoupS, tlist_t2, H)
    np.save("./redfield_first_t2", t2_list)


if __name__ == "__main__":
    main()


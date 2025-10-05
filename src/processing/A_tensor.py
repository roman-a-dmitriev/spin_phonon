import copy
import numpy as np
from itertools import product
from constants import *
from default_parameters import *
from processing.parse_orca_outputs import get_coord, get_mass_scaled_hessian, get_mass
from processing.calculate_derivatives_xyz import get_gradient
from config import FIRST_DERIVATIVE_A_DIR, SECOND_DERIVATIVE_A_DIR, EPR_A_DIR, FREQ_A_DIR, ALL_A_DIR
from processing.convert_derivatives_from_xyz_to_q import dg_xyz_to_q_new, get_from_hess_freq_and_L_matrix


# Reeds the calculated g-tensor from ORCA output file
def get_A_tensor(path_to_orca_output_file):
    with open(path_to_orca_output_file, "r") as f:
        orca_output = f.read().splitlines()
    A = np.empty([3, 3])
    for k, line in enumerate(orca_output):
        if "Total HFC matrix (all values in MHz):" in line:
            for i in range(3):
                A_str = orca_output[k + i + 2].split()
                A[i] = [float(g) for g in A_str]
            break
    return A


# Calculate the first derivatives of g-tensor. Works with a specific directory hierarchy.
def get_dA_xyz(number_of_atoms, path_to_first_derivatives_top_level_dir, perturb_distance):
    coord_label_list = ["x", "y", "z"]
    coord_label_length = len(coord_label_list)
    dg_xyz = np.empty([number_of_atoms * coord_label_length, 3, 3])
    for i in range(number_of_atoms):
        for j, coord_label in zip(range(coord_label_length), coord_label_list):
            path_tmp = path_to_first_derivatives_top_level_dir / str(i + 1) / coord_label
            path_minus = path_tmp / "minus" / "std.out"
            path_plus = path_tmp / "plus" / "std.out"

            g_minus = get_A_tensor(path_minus)
            g_plus = get_A_tensor(path_plus)

            dg_xyz[3 * i + j] = get_gradient(g_plus, g_minus, perturb_distance)

    return dg_xyz


# Calculate back and forward perturbations of g-tensor (same as the ones used in first derivatives calculation of
# g-tensor, function "get_dg_xyz"). This function is used during the evaluation of the second order derivatives
# of g-tensor w.r.t. Cartesian coordinates.
def get_dA_xyz_plus_minus(number_of_atoms, path_to_first_derivatives_top_level_dir):
    coord_label_list = ["x", "y", "z"]
    coord_label_length = len(coord_label_list)
    dg_xyz_plus = np.empty([number_of_atoms * coord_label_length, 3, 3])
    dg_xyz_minus = np.empty([number_of_atoms * coord_label_length, 3, 3])
    for i in range(number_of_atoms):
        for j, coord_label in zip(range(coord_label_length), coord_label_list):
            path_tmp = path_to_first_derivatives_top_level_dir / str(i + 1) / coord_label
            path_minus = path_tmp / "minus" / "std.out"
            path_plus = path_tmp / "plus" / "std.out"

            g_minus = get_A_tensor(path_minus)
            g_plus = get_A_tensor(path_plus)

            dg_xyz_plus[3 * i + j] = g_plus
            dg_xyz_minus[3 * i + j] = g_minus

    return dg_xyz_plus, dg_xyz_minus


def get_d2A_xyz(number_of_atoms, path_to_first_derivatives_top_level_dir, g_tensor, path_to_second_diagonal,
                path_to_second_off_diagonal, perturb_distance):
    # get the information from the original input file
    # initial_coord, _, _ = get_coord(path_to_input)

    # get the number of atoms in the molecule
    # number_of_atoms = len(initial_coord)

    # declare an array for second derivatives of g-tensor
    # d2g = np.zeros((number_of_atoms * 3, number_of_atoms * 3))
    d2g = np.empty([number_of_atoms * 3, number_of_atoms * 3, 3, 3])

    dg_xyz_plus, dg_xyz_minus = get_dA_xyz_plus_minus(number_of_atoms, path_to_first_derivatives_top_level_dir)

    coord = ["x", "y", "z"]

    # Somewhat complex form of the next nested loop is due to the way I calculated second derivatives of g-tensor. I
    # have it in two parts: derivatives w.r.t. the same atom and its coordinates, and w.r.t. different atoms. So now I
    # have to separately deal with this two-part simulation data. The goal is to have all second derivatives as
    # one huge matrix d2g_full.

    # First, cycle over pairs of atoms.
    for i in range(number_of_atoms):
        for j in range(i + 1, number_of_atoms):
            # Second, cycle over pairs of [x ,y ,z] coordinates.
            for k1, k2 in product(range(3), range(3)):
                # Get the first derivatives.
                g_first_minus_1 = dg_xyz_minus[3 * i + k1]
                g_first_plus_1 = dg_xyz_plus[3 * i + k1]

                g_first_minus_2 = dg_xyz_minus[3 * j + k2]
                g_first_plus_2 = dg_xyz_plus[3 * j + k2]

                # Get second derivatives.
                path_second_tmp = path_to_second_off_diagonal / f"{i + 1}_{j + 1}"
                path_second_plus = path_second_tmp / f"{coord[k1]}{coord[k2]}" / "plus" / "std.out"
                path_second_minus = path_second_tmp / f"{coord[k1]}{coord[k2]}" / "minus" / "std.out"

                g_second_plus = get_A_tensor(path_second_plus)
                g_second_minus = get_A_tensor(path_second_minus)

                g_tmp = ((0.5 / (perturb_distance ** 2)) * (g_second_plus + g_second_minus + 2 * g_tensor
                                                            - g_first_plus_1 - g_first_minus_1
                                                            - g_first_plus_2 - g_first_minus_2))

                d2g[3 * i + k1, 3 * j + k2] = g_tmp

    # If both atoms from a pair i, j are the same, extract the data from the correct directory.
    # I go only over diagonal and above diagonal elements since all the second derivative matrix should be symmetric.
    for i_is_j in range(number_of_atoms):
        for k1 in range(3):
            for k2 in range(k1, 3):
                # Get the first derivatives.
                g_first_minus_1 = dg_xyz_minus[3 * i_is_j + k1]
                g_first_plus_1 = dg_xyz_plus[3 * i_is_j + k1]

                g_first_minus_2 = dg_xyz_minus[3 * i_is_j + k2]
                g_first_plus_2 = dg_xyz_plus[3 * i_is_j + k2]

                # If coordinates are the same, use the corresponding expression for the second derivative.
                if k1 == k2:
                    # Redefine index just for transparency.
                    k1_is_k2 = k1
                    # f_xx formula from wiki page.
                    d2g[3 * i_is_j + k1_is_k2, 3 * i_is_j + k1_is_k2] = (
                            (1 / (perturb_distance ** 2)) * (g_first_plus_1 + g_first_minus_1 - 2 * g_tensor))
                else:
                    # f_xy formula from wiki page.
                    # Get the second derivatives.
                    # path_second_tmp = path_to_second_diagonal / str(i_is_j + 1)
                    path_second_tmp = path_to_second_diagonal / f"{i_is_j + 1}_{i_is_j + 1}"
                    path_second_plus = path_second_tmp / f"{coord[k1]}{coord[k2]}" / "plus" / "std.out"
                    path_second_minus = path_second_tmp / f"{coord[k1]}{coord[k2]}" / "minus" / "std.out"

                    g_second_plus = get_A_tensor(path_second_plus)
                    g_second_minus = get_A_tensor(path_second_minus)
                    d2g[3 * i_is_j + k1, 3 * i_is_j + k2] = ((0.5 / (perturb_distance ** 2))
                                                             * (g_second_plus + g_second_minus + 2 * g_tensor
                                                                - g_first_plus_1 - g_first_minus_1
                                                                - g_first_plus_2 - g_first_minus_2))
    # Copy upper-diagonal elements to lower diagonal and make the matrix of second derivatives symmetric.
    d2g_full = copy.deepcopy(d2g)
    for i in range(3 * number_of_atoms):
        for j in range(i + 1, 3 * number_of_atoms):
            d2g_full[j, i] = d2g[i, j]
    return d2g_full


def main():
    A_tensor_unperturbed = get_A_tensor(EPR_A_DIR / "std.out")
    initial_coord, st, en = get_coord(EPR_A_DIR / "system.inp")
    number_of_atoms = len(initial_coord)
    # number_of_modes, freq_cm, normal_modes_vectors_scaled = get_vibrational_data(FREQ_A_DIR / "std.out")
    # hess = get_hessian(FREQ_A_DIR / "system.hess")
    masses_amu = get_mass(FREQ_A_DIR / "system.hess")
    # masses_au = PROTON_MASS_AU * masses_amu
    hess_mass_scaled_au = get_mass_scaled_hessian(FREQ_A_DIR / "system.hess")

    path_to_second_diagonal = SECOND_DERIVATIVE_A_DIR / "dirs"
    path_to_second_off_diagonal = SECOND_DERIVATIVE_A_DIR / "dirs"

    # perturbation distance used in the simulations, converted from angstrom to bohr
    perturb_distance = PERTURB_DISTANCE_ANGSTROM_DEFAULT * ANGSTROM_TO_AU

    dA_xyz = get_dA_xyz(number_of_atoms, FIRST_DERIVATIVE_A_DIR / "dirs", perturb_distance)
    d2A_xyz = get_d2A_xyz(number_of_atoms, FIRST_DERIVATIVE_A_DIR / "dirs", A_tensor_unperturbed,
                          path_to_second_diagonal, path_to_second_off_diagonal, perturb_distance)

    mass_scaled_hess = hess_mass_scaled_au
    freq_cm, L_matrix = get_from_hess_freq_and_L_matrix(mass_scaled_hess)
    mass_amu = masses_amu

    dA_q, d2A_q = dg_xyz_to_q_new(dA_xyz, d2A_xyz, L_matrix, mass_amu, freq_cm)

    np.save(ALL_A_DIR / "A_tensor_unperturbed.npy", A_tensor_unperturbed)
    np.save(ALL_A_DIR / "freq_cm.npy", freq_cm)
    np.save(ALL_A_DIR / "dA_q.npy", dA_q)
    np.save(ALL_A_DIR / "d2A_q.npy", d2A_q)


if __name__ == "__main__":
    main()

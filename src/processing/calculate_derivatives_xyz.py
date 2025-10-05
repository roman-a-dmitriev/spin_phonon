import copy
import numpy as np
from itertools import product
from constants import ANGSTROM_TO_AU
from default_parameters import *
from processing.parse_orca_outputs import get_gtensor
from config import FIRST_DERIVATIVE_DIR, SECOND_DERIVATIVE_DIR, BASIC_DIR, DERIVED_DIR


# Calculates gradients for scalars as well as matrices; works for both lists and np.array
def get_gradient(plus, minus, delta):
    return (np.asarray(plus) - np.asarray(minus)) / 2.0 / delta


# Calculate the first derivatives of g-tensor. Works with a specific directory hierarchy.
def get_dg_xyz(number_of_atoms, path_to_first_derivatives_top_level_dir, perturb_distance):
    coord_label_list = ["x", "y", "z"]
    coord_label_length = len(coord_label_list)
    dg_xyz = np.empty([number_of_atoms * coord_label_length, 3, 3])
    for i in range(number_of_atoms):
        for j, coord_label in zip(range(coord_label_length), coord_label_list):
            path_tmp = path_to_first_derivatives_top_level_dir / str(i + 1) / coord_label
            path_minus = path_tmp / "minus" / "std.out"
            path_plus = path_tmp / "plus" / "std.out"

            g_minus = get_gtensor(path_minus)
            g_plus = get_gtensor(path_plus)

            dg_xyz[3 * i + j] = get_gradient(g_plus, g_minus, perturb_distance)

    return dg_xyz


# Calculate back and forward perturbations of g-tensor (same as the ones used in first derivatives calculation of
# g-tensor, function "get_dg_xyz"). This function is used during the evaluation of the second order derivatives
# of g-tensor w.r.t. Cartesian coordinates.
def get_dg_xyz_plus_minus(number_of_atoms, path_to_first_derivatives_top_level_dir):
    coord_label_list = ["x", "y", "z"]
    coord_label_length = len(coord_label_list)
    dg_xyz_plus = np.empty([number_of_atoms * coord_label_length, 3, 3])
    dg_xyz_minus = np.empty([number_of_atoms * coord_label_length, 3, 3])
    for i in range(number_of_atoms):
        for j, coord_label in zip(range(coord_label_length), coord_label_list):
            path_tmp = path_to_first_derivatives_top_level_dir / str(i + 1) / coord_label
            path_minus = path_tmp / "minus" / "std.out"
            path_plus = path_tmp / "plus" / "std.out"

            g_minus = get_gtensor(path_minus)
            g_plus = get_gtensor(path_plus)

            dg_xyz_plus[3 * i + j] = g_plus
            dg_xyz_minus[3 * i + j] = g_minus

    return dg_xyz_plus, dg_xyz_minus


def get_d2g_xyz(number_of_atoms, path_to_first_derivatives_top_level_dir, g_tensor, path_to_second_diagonal,
                path_to_second_off_diagonal, perturb_distance):
    # get the information from the original input file
    # initial_coord, _, _ = get_coord(path_to_input)

    # get the number of atoms in the molecule
    # number_of_atoms = len(initial_coord)

    # declare an array for second derivatives of g-tensor
    # d2g = np.zeros((number_of_atoms * 3, number_of_atoms * 3))
    d2g = np.empty([number_of_atoms * 3, number_of_atoms * 3, 3, 3])

    dg_xyz_plus, dg_xyz_minus = get_dg_xyz_plus_minus(number_of_atoms, path_to_first_derivatives_top_level_dir)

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

                g_second_plus = get_gtensor(path_second_plus)
                g_second_minus = get_gtensor(path_second_minus)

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

                    g_second_plus = get_gtensor(path_second_plus)
                    g_second_minus = get_gtensor(path_second_minus)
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
    # Due to the way this code was chronologically developed, I have two separate directories which have to be combined
    # to obtain the data necessary to evaluate the full second derivative. Diagonal part has the simulations on the
    # perturbed geometries that correspond to the displacements w.r.t. the coordinates of the same atom, while
    # off-diagonal part contains the rest of the data.
    # path_to_second_diagonal = SECOND_DERIVATIVE_DIR / "output_perturbations_second" / "dirs"
    # path_to_second_off_diagonal = SECOND_DERIVATIVE_DIR / "dg_second_full" / "dirs"
    path_to_second_diagonal = SECOND_DERIVATIVE_DIR / "dirs"
    path_to_second_off_diagonal = SECOND_DERIVATIVE_DIR / "dirs"

    # perturbation distance used in the simulations, converted from angstrom to bohr
    perturb_distance = PERTURB_DISTANCE_ANGSTROM_DEFAULT * ANGSTROM_TO_AU

    number_of_atoms = np.load(BASIC_DIR / "number_of_atoms.npy")
    gtensor_unperturbed = np.load(BASIC_DIR / "gtensor_unperturbed.npy")

    dg_xyz = get_dg_xyz(number_of_atoms, FIRST_DERIVATIVE_DIR / "dirs", perturb_distance)
    d2g_xyz = get_d2g_xyz(number_of_atoms, FIRST_DERIVATIVE_DIR / "dirs", gtensor_unperturbed,
                          path_to_second_diagonal, path_to_second_off_diagonal, perturb_distance)

    np.save(DERIVED_DIR / "dg_xyz.npy", dg_xyz)
    np.save(DERIVED_DIR / "d2g_xyz.npy", d2g_xyz)


if __name__ == "__main__":
    main()

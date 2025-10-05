import sympy as sp
import copy
import numpy as np
from itertools import product
from SymbolicFunction6D import SymbolicFunction6D


def create_array_with_single_one(shape, position):
    arr = np.zeros(shape)
    arr[position] = 1
    return arr


# This test checks if the script which calculates second derivatives of g-tensor w.r.t. Cartesian coordinates is working
# correctly. The script is used on a 6 variable double differentiable function (it represents 2 atom system), for which
# all the derivatives can be evaluated analytically. Script results are then compared with analytical results. Note:
# there's no input for this test since all the necessary variables are obtained from the analytical test function
# "expr".
def test_get_d2g_xyz(precision=0.0001, perturb_distance=0.01):
    # Create a function of 6 variables.
    x1, y1, z1, x2, y2, z2 = sp.symbols('x1 y1 z1 x2 y2 z2')
    expr = x1 ** 3 + y1 ** 3 + z1 ** 3 + x1 * y2 * z1 + x2 ** 3 + y2 ** 3 + z2 ** 3 + x2 * z2 ** 2
    f6d = SymbolicFunction6D(expr)

    # Choose an arbitrary point, at and around which all the variables will be evaluated.
    point = np.array([1, 2, 3, 4, 5, 6])
    # Calculate analytic second derivatives, to be compared with later.
    d2g_official = f6d.evaluate_second_derivatives(point)

    # Define some extra variables for convenience: dimensionality, number of atoms, number of coordinate components per
    # atom.
    dim = 6
    number_of_atoms = 2
    n_coord = 3

    # Initialize and then evaluate the function at the points necessary for finite difference evaluation of second
    # derivative.
    first_points_plus = np.empty([dim, dim])
    first_points_minus = np.empty([dim, dim])

    first_shift = perturb_distance * np.eye(dim)
    for i in range(dim):
        first_points_plus[i] = point + first_shift[i]
        first_points_minus[i] = point - first_shift[i]

    second_points_plus = np.empty([dim, dim, dim])
    second_points_minus = np.empty([dim, dim, dim])
    for i, j in product(range(number_of_atoms), range(number_of_atoms)):
        for k1, k2 in product(range(n_coord), range(n_coord)):
            second_points_plus[n_coord * i + k1, n_coord * j + k2] = \
                (point +
                 perturb_distance * create_array_with_single_one(dim, n_coord * i + k1) +
                 perturb_distance * create_array_with_single_one(dim, n_coord * j + k2))
            second_points_minus[n_coord * i + k1, n_coord * j + k2] = \
                (point -
                 perturb_distance * create_array_with_single_one(dim, n_coord * i + k1) -
                 perturb_distance * create_array_with_single_one(dim, n_coord * j + k2))

    # Initialize the array for second derivatives, similarly to the actual function "get_second_derivative_cartesian".
    d2g = np.empty([number_of_atoms * 3, number_of_atoms * 3])

    # g-tensor is replaced by a scalar, without the loss of generality.
    g_tensor = f6d.evaluate_function(point)

    # Next code is identical to the actual function the is being tested, "get_second_derivative_cartesian".
    for i in range(number_of_atoms):
        for j in range(i + 1, number_of_atoms):
            for k1, k2 in product(range(3), range(3)):
                g_first_minus_1 = f6d.evaluate_function(first_points_minus[3 * i + k1])
                g_first_plus_1 = f6d.evaluate_function(first_points_plus[3 * i + k1])

                g_first_minus_2 = f6d.evaluate_function(first_points_minus[3 * j + k2])
                g_first_plus_2 = f6d.evaluate_function(first_points_plus[3 * j + k2])

                g_second_plus = f6d.evaluate_function(second_points_plus[3 * i + k1, 3 * j + k2])
                g_second_minus = f6d.evaluate_function(second_points_minus[3 * i + k1, 3 * j + k2])

                g_tmp = ((0.5 / (perturb_distance ** 2)) * (g_second_plus + g_second_minus + 2 * g_tensor
                                                            - g_first_plus_1 - g_first_minus_1
                                                            - g_first_plus_2 - g_first_minus_2))

                d2g[3 * i + k1, 3 * j + k2] = g_tmp

    for i_is_j in range(number_of_atoms):
        for k1 in range(3):
            for k2 in range(k1, 3):
                g_first_minus_1 = f6d.evaluate_function(first_points_minus[3 * i_is_j + k1])
                g_first_plus_1 = f6d.evaluate_function(first_points_plus[3 * i_is_j + k1])

                g_first_minus_2 = f6d.evaluate_function(first_points_minus[3 * i_is_j + k2])
                g_first_plus_2 = f6d.evaluate_function(first_points_plus[3 * i_is_j + k2])

                if k1 == k2:
                    k1_is_k2 = k1
                    d2g[3 * i_is_j + k1_is_k2, 3 * i_is_j + k1_is_k2] = (
                            (1 / (perturb_distance ** 2)) * (g_first_plus_1 + g_first_minus_1 - 2 * g_tensor))
                else:
                    g_second_plus = f6d.evaluate_function(second_points_plus[3 * i_is_j + k1, 3 * i_is_j + k2])
                    g_second_minus = f6d.evaluate_function(second_points_minus[3 * i_is_j + k1, 3 * i_is_j + k2])
                    d2g[3 * i_is_j + k1, 3 * i_is_j + k2] = ((0.5 / (perturb_distance ** 2))
                                                             * (g_second_plus + g_second_minus + 2 * g_tensor
                                                                - g_first_plus_1 - g_first_minus_1
                                                                - g_first_plus_2 - g_first_minus_2))
    d2g_full = copy.deepcopy(d2g)
    for i in range(3 * number_of_atoms):
        for j in range(i + 1, 3 * number_of_atoms):
            d2g_full[j, i] = d2g[i, j]

    # Compare all the second derivatives, numerically evaluated in the code, with the analytical (true) results.
    for i, j in product(range(6), range(6)):
        assert abs(d2g_full[i, j] - d2g_official[i, j]) < precision

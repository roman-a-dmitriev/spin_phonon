import sympy as sp
import numpy as np
from SymbolicFunction6D import SymbolicFunction6D
from getters import get_gradient


def test_get_dg_xyz(precision=0.0001, perturb_distance=0.001):
    # Create a function of 6 variables.
    x1, y1, z1, x2, y2, z2 = sp.symbols('x1 y1 z1 x2 y2 z2')
    expr = x1 ** 3 + y1 ** 3 + z1 ** 3 + x1 * y2 * z1 + x2 ** 3 + y2 ** 3 + z2 ** 3 + x2 * z2 ** 2
    f6d = SymbolicFunction6D(expr)

    # Choose an arbitrary point, at and around which all the variables will be evaluated.
    point = np.array([1, 2, 3, 4, 5, 6])
    # Calculate analytic second derivatives, to be compared with later.
    dg_official = f6d.evaluate_first_derivatives(point)

    # Define some extra variables for convenience: dimensionality, number of atoms, number of coordinate components per
    # atom.
    dim = 6
    number_of_atoms = 2
    n_coord = 3

    # Initialize and then evaluate the function at the points necessary for finite difference evaluation of first
    # derivative.
    first_points_plus = np.empty([dim, dim])
    first_points_minus = np.empty([dim, dim])

    first_shift = perturb_distance * np.eye(dim)
    for i in range(dim):
        first_points_plus[i] = point + first_shift[i]
        first_points_minus[i] = point - first_shift[i]

    # Initialize the array for second derivatives, similarly to the actual function "get_second_derivative_cartesian".
    dg = np.empty(number_of_atoms * 3)

    for i in range(number_of_atoms):
        for j in range(n_coord):

            g_minus = f6d.evaluate_function(first_points_minus[3 * i + j])
            g_plus = f6d.evaluate_function(first_points_plus[3 * i + j])

            dg[3 * i + j] = get_gradient(g_plus, g_minus, perturb_distance)

    # Compare all the second derivatives, numerically evaluated in the code, with the analytical (true) results.
    for i in range(6):
        assert abs(dg[i] - dg_official[i]) < precision

# A code for a simple differentiable symbolic function in 6D. Used solely to test if the second derivative calculation
# is correct. It's not meant to be transferable to ND.
import sympy as sp
import numpy as np


class SymbolicFunction6D:
    def __init__(self, func_expr):
        # Define the variables
        self.x1, self.y1, self.z1, self.x2, self.y2, self.z2 = sp.symbols('x1 y1 z1 x2 y2 z2')
        self.f = func_expr

        # Precompute first and second derivatives
        self.first_derivatives = np.array([
            sp.diff(self.f, self.x1),
            sp.diff(self.f, self.y1),
            sp.diff(self.f, self.z1),
            sp.diff(self.f, self.x2),
            sp.diff(self.f, self.y2),
            sp.diff(self.f, self.z2)
        ])

        tmp = np.empty([6, 6], dtype=object)
        for i, coord1 in zip(range(6), [self.x1, self.y1, self.z1, self.x2, self.y2, self.z2]):
            for j, coord2 in zip(range(6), [self.x1, self.y1, self.z1, self.x2, self.y2, self.z2]):
                tmp[i, j] = sp.diff(self.f, coord1, coord2)
        self.second_derivatives = tmp

    def evaluate_function(self, coord):
        x1_val, y1_val, z1_val, x2_val, y2_val, z2_val = coord[0], coord[1], coord[2], coord[3], coord[4], coord[5]
        subs = {self.x1: x1_val, self.y1: y1_val, self.z1: z1_val, self.x2: x2_val, self.y2: y2_val, self.z2: z2_val}
        return self.f.subs(subs).evalf()

    def evaluate_first_derivatives(self, coord):
        x1_val, y1_val, z1_val, x2_val, y2_val, z2_val = coord[0], coord[1], coord[2], coord[3], coord[4], coord[5]
        subs = {self.x1: x1_val, self.y1: y1_val, self.z1: z1_val, self.x2: x2_val, self.y2: y2_val, self.z2: z2_val}
        return np.array([v.subs(subs).evalf() for v in self.first_derivatives])

    def evaluate_second_derivatives(self, coord):
        x1_val, y1_val, z1_val, x2_val, y2_val, z2_val = coord[0], coord[1], coord[2], coord[3], coord[4], coord[5]
        subs = {self.x1: x1_val, self.y1: y1_val, self.z1: z1_val, self.x2: x2_val, self.y2: y2_val, self.z2: z2_val}
        return np.array([[v.subs(subs).evalf() for v in w] for w in self.second_derivatives])

# edited AI generated code for a simple differentiable symbolic function in 3D.
import sympy as sp
import numpy as np


# Example usage:
# x, y, z = sp.symbols('x y z')
# expr = sp.sin(x * y) + sp.exp(y * z) + x * z**2
# f3d = SymbolicFunction3D(expr)
class SymbolicFunction3D:
    def __init__(self, func_expr):
        # Define the variables
        self.x, self.y, self.z = sp.symbols('x y z')
        self.f = func_expr

        # Precompute first and second derivatives
        self.first_derivatives = [
            sp.diff(self.f, self.x),
            sp.diff(self.f, self.y),
            sp.diff(self.f, self.z)
        ]

        self.second_derivatives = np.array([
            sp.diff(self.f, self.x, 2),
            sp.diff(self.f, self.y, 2),
            sp.diff(self.f, self.z, 2),
            sp.diff(self.f, self.x, self.y),
            sp.diff(self.f, self.x, self.z),
            sp.diff(self.f, self.y, self.z)
        ])

    def evaluate_function(self, x_val, y_val, z_val):
        subs = {self.x: x_val, self.y: y_val, self.z: z_val}
        return self.f.subs(subs).evalf()

    def evaluate_first_derivatives(self, x_val, y_val, z_val):
        subs = {self.x: x_val, self.y: y_val, self.z: z_val}
        return [v.subs(subs).evalf() for v in self.first_derivatives]

    def evaluate_second_derivatives(self, x_val, y_val, z_val):
        subs = {self.x: x_val, self.y: y_val, self.z: z_val}
        return [v.subs(subs).evalf() for v in self.second_derivatives]

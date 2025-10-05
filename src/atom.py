# my 1st module btw;)
import math
import copy

import numpy as np
from scipy.spatial.transform import Rotation as R


# introduce some classes to work with atom-like objects
# I think that these classes should be similar to any other chemistry software
# e.g. Tinker uses similar notation
class AtomType:
    def __init__(self, chemical_symbol, weight, color, size):
        self.name = chemical_symbol
        self.weight = weight
        self.color = color
        self.size = size


class Atom:
    def __init__(self, atomtype: AtomType, x, y, z):
        self.atomtype = atomtype
        self.x = x
        self.y = y
        self.z = z

    # allows print() to correctly print out a list of objects
    def __repr__(self):
        return str(self)

    # if object is printed, it gives a sting that has atom type and (x, y, z) coordinates
    def __str__(self):
        return f"{self.atomtype.name} {self.x} {self.y} {self.z}"

    # generates a single atom entry string for .xyz format
    def xyz(self):
        return ' '.join([self.atomtype.name, str(self.x), str(self.y), str(self.z)])

    # returns a vector of length 3 that contains (x, y, z) coordinates of the atom
    def getxyz(self):
        return np.array([self.x, self.y, self.z])

    # assigns new coordinates to the atom from a given vector of length 3
    def assxyz(self, v):
        self.x = v[0]
        self.y = v[1]
        self.z = v[2]


# home-made periodic table
PT = dict(
    hydrogen=AtomType("H", 1.00784, "w", 10),
    nitrogen=AtomType("N", 14.0067, "b", 50),
    lead=AtomType("Pb", 207.2, "k", 100),
    carbon=AtomType("C", 12.011, "r", 50),
    iodine=AtomType("I", 126.90447, "m", 75),
    tin=AtomType("Sn", 118.710, "g", 75),
    copper=AtomType("Cu", 63.546, "b", 60),
    vanadium=AtomType("V", 50.942, "b", 60),
    oxygen=AtomType("O", 15.999, "r", 50),
    fluorine=AtomType("F", 18.998, "g", 45),
    neon=AtomType("Ne", 20.180, "c", 40),
    sodium=AtomType("Na", 22.990, "y", 60),
    magnesium=AtomType("Mg", 24.305, "g", 60),
    aluminium=AtomType("Al", 26.982, "w", 70),
    silicon=AtomType("Si", 28.085, "g", 70),
    phosphorus=AtomType("P", 30.974, "o", 50),
    sulphur=AtomType("S", 32.06, "y", 50),
    chlorine=AtomType("Cl", 35.45, "g", 45),
    argon=AtomType("Ar", 39.948, "c", 40),
    potassium=AtomType("K", 39.098, "y", 70),
    calcium=AtomType("Ca", 40.078, "g", 70),
    scandium=AtomType("Sc", 44.956, "b", 75),
    titanium=AtomType("Ti", 47.867, "b", 75),
    chromium=AtomType("Cr", 51.996, "b", 75),
    manganese=AtomType("Mn", 54.938, "b", 75),
    iron=AtomType("Fe", 55.845, "b", 75),
    cobalt=AtomType("Co", 58.933, "b", 75),
    nickel=AtomType("Ni", 58.693, "b", 75),
    zinc=AtomType("Zn", 65.38, "b", 75),
    gallium=AtomType("Ga", 69.723, "w", 75),
    germanium=AtomType("Ge", 72.63, "g", 75),
    arsenic=AtomType("As", 74.922, "o", 60),
    selenium=AtomType("Se", 78.971, "y", 60),
    bromine=AtomType("Br", 79.904, "g", 55),
    krypton=AtomType("Kr", 83.798, "c", 50),
    rubidium=AtomType("Rb", 85.468, "y", 80),
    strontium=AtomType("Sr", 87.62, "g", 80),
    yttrium=AtomType("Y", 88.906, "b", 85),
    zirconium=AtomType("Zr", 91.224, "b", 85),
    niobium=AtomType("Nb", 92.906, "b", 85),
    molybdenum=AtomType("Mo", 95.95, "b", 85),
    technetium=AtomType("Tc", 98.0, "b", 85),
    ruthenium=AtomType("Ru", 101.07, "b", 85),
    rhodium=AtomType("Rh", 102.91, "b", 85),
    palladium=AtomType("Pd", 106.42, "b", 85),
    silver=AtomType("Ag", 107.87, "b", 85),
    cadmium=AtomType("Cd", 112.41, "b", 85),
    indium=AtomType("In", 114.82, "w", 85),
    antimony=AtomType("Sb", 121.76, "o", 70),
    tellurium=AtomType("Te", 127.6, "y", 70),
    xenon=AtomType("Xe", 131.29, "c", 60),
    caesium=AtomType("Cs", 132.91, "y", 90),
    barium=AtomType("Ba", 137.33, "g", 90),
    lanthanum=AtomType("La", 138.91, "b", 95),
    cerium=AtomType("Ce", 140.12, "b", 95),
    praseodymium=AtomType("Pr", 140.91, "b", 95),
    neodymium=AtomType("Nd", 144.24, "b", 95),
    promethium=AtomType("Pm", 145.0, "b", 95),
    samarium=AtomType("Sm", 150.36, "b", 95),
    europium=AtomType("Eu", 151.96, "b", 95),
    gadolinium=AtomType("Gd", 157.25, "b", 95),
    terbium=AtomType("Tb", 158.93, "b", 95),
    dysprosium=AtomType("Dy", 162.5, "b", 95),
    holmium=AtomType("Ho", 164.93, "b", 95),
    erbium=AtomType("Er", 167.26, "b", 95),
    thulium=AtomType("Tm", 168.93, "b", 95),
    ytterbium=AtomType("Yb", 173.05, "b", 95),
    lutetium=AtomType("Lu", 174.97, "b", 95),
    hafnium=AtomType("Hf", 178.49, "b", 95),
    tantalum=AtomType("Ta", 180.95, "b", 95),
    tungsten=AtomType("W", 183.84, "b", 95),
    rhenium=AtomType("Re", 186.21, "b", 95),
    osmium=AtomType("Os", 190.23, "b", 95),
    iridium=AtomType("Ir", 192.22, "b", 95),
    platinum=AtomType("Pt", 195.08, "b", 95),
    gold=AtomType("Au", 196.97, "b", 95),
    mercury=AtomType("Hg", 200.59, "b", 95),
    thallium=AtomType("Tl", 204.38, "w", 90),
    bismuth=AtomType("Bi", 208.98, "o", 90),
    polonium=AtomType("Po", 209.0, "y", 85),
    astatine=AtomType("At", 210.0, "g", 80),
    radon=AtomType("Rn", 222.0, "c", 75)
)



# get an atom_type based on chemical symbol (!!! must be one of the atom_types available in PT )
# case-sensitive
def assign_atom_type(chemical_symbol):
    return [j for i, j in PT.items() if j.name == chemical_symbol][0]


# this function reads atomic data from an .xyz file while dropping first two lines
# it assigns "Atom" class to the data
def read_xyz(address):
    structure = []
    with open(address, "r") as f:
        read_data = f.read()
    l1 = read_data.splitlines()
    del l1[0:2]
    for line in l1:
        l2 = line.split()
        structure.append(Atom(assign_atom_type(l2[0]), float(l2[1]), float(l2[2]), float(l2[3])))
    return structure


# creates a new_atom of the same atom_type shifted from an input atom by a vector (ref_x, ref_y, ref_z)
def atom_shift(atom, ref_x, ref_y, ref_z):
    new_atom = copy.deepcopy(atom)
    new_atom.x = atom.x + ref_x
    new_atom.y = atom.y + ref_y
    new_atom.z = atom.z + ref_z
    return new_atom


# calculates a geometrical distance between 2 atoms in 3D
def atom_distance(atom1, atom2):
    return math.sqrt((atom1.x - atom2.x)**2 +
                     (atom1.y - atom2.y)**2 +
                     (atom1.z - atom2.z)**2)


# this function creates a copy of an atom by rotating it around a specified axis by a "deg" angle in degrees
# the original atom remains unchanged
def wrotor(atom, axis, deg):
    a = copy.deepcopy(atom)
    r = R.from_euler(axis, deg, degrees=True)
    rez = r.apply([atom.x, atom.y, atom.z])
    a.x = rez[0]
    a.y = rez[1]
    a.z = rez[2]
    return a


# converts unit cell dimensions into 3 basis vectors in the form of unit cell tensor.
# Output format is a list of strings (I think)
# For unit cell tensor, see: https://en.wikipedia.org/wiki/Fractional_coordinates
def uc_dimensions_to_vectors_string(a, b, c, alpha, betta, gamma):
    cx = c * math.cos(math.radians(betta))
    cy = (c * (math.cos(math.radians(alpha)) - math.cos(math.radians(betta)) * math.cos(math.radians(gamma)))
          / math.sin(math.radians(gamma)))
    cz = math.sqrt(c ** 2 - cx ** 2 - cy ** 2)
    return [f'{a} 0.0 0.0',
            f'{b * math.cos(math.radians(gamma))} {b * math.sin(math.radians(gamma))} 0.0',
            f'{cx} {cy} {cz}']


# same as previous function, but output format is numpy array
def uc_dimensions_to_vectors_varray(a, b, c, alpha, betta, gamma):
    cx = c * math.cos(math.radians(betta))
    cy = (c * (math.cos(math.radians(alpha)) - math.cos(math.radians(betta)) * math.cos(math.radians(gamma)))
          / math.sin(math.radians(gamma)))
    cz = math.sqrt(c ** 2 - cx ** 2 - cy ** 2)
    return np.array([[a, 0.0, 0.0],
                     [b * math.cos(math.radians(gamma)), b * math.sin(math.radians(gamma)), 0.0],
                     [cx, cy, cz]])


# eliminate duplicates and retain the order
def f12(seq):
    # Raymond Hettinger
    # https://twitter.com/raymondh/status/944125570534621185
    return list(dict.fromkeys(seq))


# calculates a normal vector to a plane defined by 3 points (or atoms)
def plane_norm(atom1, atom2, atom3):
    # coordinates of 3 atoms
    p1 = np.array([atom1.x, atom1.y, atom1.z])
    p2 = np.array([atom2.x, atom2.y, atom2.z])
    p3 = np.array([atom3.x, atom3.y, atom3.z])

    # form 2 in-plane vectors
    v1 = p3 - p1
    v2 = p2 - p1

    return np.cross(v1, v2)


# calculates angles of rotation around x-axis and z-axis for a given vector such that if rotated by these angles
# along corresponding axis, a vector will become parallel to y-axis
def to_y(x, y, z):
    rx = -math.atan2(z, y)                  # or +math.atan2(z,-y)
    y2 = y*math.cos(rx) - z * math.sin(rx)  # -> (x,y2,0)
    return rx, math.atan2(x, y2)


# calculates an angle between two vectors in 3D
# I THINK that it returns angle in radians
def angle_bw_2_vectors(np_vector1, np_vector2):
    return np.arccos(np.dot(np_vector1/np.linalg.norm(np_vector1), np_vector2/np.linalg.norm(np_vector2)))


# rotates a vector v around given axis, represented by a vector ax=[x, y, z], by a given angle theta
def universal_wrotor(v, axis, theta):
    u = axis / np.linalg.norm(axis)
    one_m_cos = 1 - math.cos(theta)
    sn = math.sin(theta)
    cs = math.cos(theta)
    rr = [[cs + u[0]**2 * one_m_cos, u[0]*u[1]*one_m_cos - u[2]*sn, u[0]*u[2]*one_m_cos + u[1]*sn],
          [u[1]*u[0]*one_m_cos + u[2]*sn, cs + u[1]**2 * one_m_cos, u[1]*u[2]*one_m_cos - u[0]*sn],
          [u[2]*u[0]*one_m_cos - u[1]*sn, u[2]*u[1]*one_m_cos + u[0]*sn, cs + u[2]**2 * one_m_cos]]
    return np.matmul(rr, v)

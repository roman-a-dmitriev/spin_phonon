import sys
import numpy as np
from config import FREQ_DIR, EPR_DIR, BASIC_DIR
from constants import *


# Reeds the calculated g-tensor from ORCA output file
def get_gtensor(path_to_orca_output_file):
    with open(path_to_orca_output_file, "r") as f:
        orca_output = f.read().splitlines()
    g = np.empty([3, 3])
    for k, line in enumerate(orca_output):
        if "The g-matrix:" in line:
            for i in range(3):
                g_str = orca_output[k + i + 1].split()
                g[i] = [float(g) for g in g_str]
            break
    return g


# Get the coordinates block and its location from ORCA input file.
# Following the convention, this block is indicated by "*" symbol in the line before and after the block.
def get_coord(path_to_orca_input_file):
    with open(path_to_orca_input_file, "r") as f:
        orca_input = f.read().splitlines()

    coord = []
    start_of_coord = -1  # line right before coord. block; must contain "*" symbol
    end_of_coord = -1  # line right after coord. block; must contain "*" symbol
    for i, line in enumerate(orca_input):
        if "*" in line:
            start_of_coord = i
            break
    if start_of_coord == -1:  # if there's no "*", exit with error
        print("coordinates not found; line before coord. block must contain *")
        sys.exit()
    for i, line in enumerate(orca_input[start_of_coord + 1:]):
        if "*" in line:
            end_of_coord = start_of_coord + 1 + i
            break
        else:
            coord.append(line)
    if end_of_coord == -1:
        print("format error; the line after coord. block must have *")
        sys.exit()
    return coord, start_of_coord, end_of_coord


# A function that reads the output of ORCA !Freq run.
# It reads the number of frequencies, frequencies themselves, and (weighed) normal modes (Lis matrix).
# NOTE: this function does not change units of any variables.
def get_vibrational_data(path_to_orca_freq_run_output_file):
    with open(path_to_orca_freq_run_output_file, "r") as f:
        orca_freq_output = f.read().splitlines()
    freq = []
    normal_modes_unsorted = []
    start_of_freq = -1  # line right before coordinates block
    start_of_modes = -1  # line right before normal modes block
    for i, line in enumerate(orca_freq_output):
        if "VIBRATIONAL FREQUENCIES" in line:
            start_of_freq = i + 4
        if "NORMAL MODES" in line:
            start_of_modes = i + 6

    # prompt an error message if no data was found
    if start_of_freq == -1:
        print("frequencies not found")
        sys.exit()
    if start_of_modes == -1:
        print("normal modes not found")
        sys.exit()

    # get the frequencies, change the type into float
    for i, line in enumerate(orca_freq_output[start_of_freq + 1:]):
        if not line.strip():  # stops at the end of frequency block which is signified by a blank line
            break
        else:
            # Append only the index 1 element of each line, which is the frequency value itself,
            # and omit the index 0 element, which is the corresponding frequency number.
            freq.append(float(line.split()[1]))

    # number of modes is equal to the total number of frequencies
    number_of_modes = len(freq)

    # gets the normal modes' portion as a 1D list
    for i, line in enumerate(orca_freq_output[start_of_modes + 1:]):
        if not line.strip():  # -//-
            break
        else:
            normal_modes_unsorted.append(line)

    # A multistep process that produces normal modes matrix (Lis) from normal modes' portion of orca output
    # It breaks the normal_modes_unsorted into "chunks" and rearranges them to form the actual matrix.
    chunk_size = 1 + number_of_modes  # +1 since there are extra lines that contain index numbers
    number_of_chunks = len(normal_modes_unsorted) // chunk_size

    normal_modes = np.empty((number_of_modes, 0))

    for i in range(number_of_chunks):
        chunk_float = []
        chunk = normal_modes_unsorted[:chunk_size]

        # removes a portion of the array that is no longer needed
        normal_modes_unsorted = normal_modes_unsorted[chunk_size:]

        # removes the line with indexes
        del chunk[0]

        for item in chunk:
            chunk_float.append([float(x) for x in item.split()][1:])

        # convert to numpy array to make it easier to reshape it
        chunk_float_np = np.array(chunk_float)

        chunk_float_np_reshaped = np.reshape(chunk_float_np, (number_of_modes, -1))
        normal_modes = np.append(normal_modes, chunk_float_np_reshaped, axis=1)

    # makes sure that the final Lis matrix is actually a square matrix
    if normal_modes.shape[0] != normal_modes.shape[1]:
        print("Normal modes matrix (Lis) is not square!")
        sys.exit()

    # convert frequency list to numpy array for consistency
    return number_of_modes, np.array(freq), normal_modes


def get_hessian(path_to_orca_hess):
    with open(path_to_orca_hess, "r") as f:
        orca_hess_output = f.read().splitlines()
    hess_unsorted = []
    start_of_hess = -1
    for i, line in enumerate(orca_hess_output):
        if "$hessian" in line:
            start_of_hess = i + 1

    # prompt an error message if no data was found
    if start_of_hess == -1:
        print("bad hessian file")
        sys.exit()

    # number of modes is equal to the total number of frequencies
    number_of_modes = int(orca_hess_output[start_of_hess])

    # gets the normal modes' portion as a 1D list
    for i, line in enumerate(orca_hess_output[start_of_hess + 1:]):
        if not line.strip():  # -//-
            break
        else:
            hess_unsorted.append(line)

    # A multistep process that produces normal modes matrix (Lis) from normal modes' portion of orca output
    # It breaks the normal_modes_unsorted into "chunks" and rearranges them to form the actual matrix.
    chunk_size = 1 + number_of_modes  # +1 since there are extra lines that contain index numbers
    number_of_chunks = len(hess_unsorted) // chunk_size

    hess = np.empty((number_of_modes, 0))

    for i in range(number_of_chunks):
        chunk_float = []
        chunk = hess_unsorted[:chunk_size]

        # removes a portion of the array that is no longer needed
        hess_unsorted = hess_unsorted[chunk_size:]

        # removes the line with indexes
        del chunk[0]

        for item in chunk:
            chunk_float.append([float(x) for x in item.split()][1:])

        # convert to numpy array to make it easier to reshape it
        chunk_float_np = np.array(chunk_float)

        chunk_float_np_reshaped = np.reshape(chunk_float_np, (number_of_modes, -1))
        hess = np.append(hess, chunk_float_np_reshaped, axis=1)

    # Make sure that the final Lis matrix is actually a square matrix
    if hess.shape[0] != hess.shape[1]:
        print("Normal modes matrix (Lis) is not square!")
        sys.exit()

    return hess


def get_mass(path_to_orca_hess):
    with open(path_to_orca_hess, "r") as f:
        orca_hess_output = f.read().splitlines()
    mass_amu = []
    start_of_mass = -1
    for i, line in enumerate(orca_hess_output):
        if "$atoms" in line:
            start_of_mass = i + 1

    # prompt an error message if no data was found
    if start_of_mass == -1:
        print("normal modes not found")
        sys.exit()

    for i, line in enumerate(orca_hess_output[start_of_mass + 1:]):
        if not line.strip():  # stops at the end of frequency block which is signified by a blank line
            break
        else:
            # Append only the index 1 element of each line, which is the mass value itself.
            mass_amu.append(float(line.split()[1]))
    return np.array(mass_amu)


def get_mass_scaled_hessian(path_to_orca_hess):
    with open(path_to_orca_hess, "r") as f:
        orca_hess_output = f.read().splitlines()
    mass_amu = []
    hess_unsorted = []
    start_of_hess = -1
    start_of_mass = -1
    for i, line in enumerate(orca_hess_output):
        if "$hessian" in line:
            start_of_hess = i + 1
        if "$atoms" in line:
            start_of_mass = i + 1

    # prompt an error message if no data was found
    if start_of_hess == -1:
        print("bad hessian file")
        sys.exit()

    if start_of_mass == -1:
        print("normal modes not found")
        sys.exit()

    for i, line in enumerate(orca_hess_output[start_of_mass + 1:]):
        if not line.strip():  # stops at the end of frequency block which is signified by a blank line
            break
        else:
            # Append only the index 1 element of each line, which is the frequency value itself,
            # and omit the index 0 element, which is the corresponding frequency number.
            mass_amu.append(float(line.split()[1]))

    # number of modes is equal to the total number of frequencies
    number_of_modes = int(orca_hess_output[start_of_hess])

    # gets the normal modes' portion as a 1D list
    for i, line in enumerate(orca_hess_output[start_of_hess + 1:]):
        if not line.strip():  # -//-
            break
        else:
            hess_unsorted.append(line)

    # A multistep process that produces normal modes matrix (Lis) from normal modes' portion of orca output
    # It breaks the normal_modes_unsorted into "chunks" and rearranges them to form the actual matrix.
    chunk_size = 1 + number_of_modes  # +1 since there are extra lines that contain index numbers
    number_of_chunks = len(hess_unsorted) // chunk_size

    hess = np.empty((number_of_modes, 0))

    for i in range(number_of_chunks):
        chunk_float = []
        chunk = hess_unsorted[:chunk_size]

        # removes a portion of the array that is no longer needed
        hess_unsorted = hess_unsorted[chunk_size:]

        # removes the line with indexes
        del chunk[0]

        for item in chunk:
            chunk_float.append([float(x) for x in item.split()][1:])

        # convert to numpy array to make it easier to reshape it
        chunk_float_np = np.array(chunk_float)

        chunk_float_np_reshaped = np.reshape(chunk_float_np, (number_of_modes, -1))
        hess = np.append(hess, chunk_float_np_reshaped, axis=1)

    # Make sure that the final Lis matrix is actually a square matrix
    if hess.shape[0] != hess.shape[1]:
        print("Normal modes matrix (Lis) is not square!")
        sys.exit()

    mass_au = PROTON_MASS_AU * np.array(mass_amu)

    # Expand mass array by repeating x,y,z per atom
    sqrt_mass_au = np.repeat(np.sqrt(mass_au), 3)

    # Build diagonal mass-scaling matrix
    mass_scaling_matrix = np.diag(1.0 / sqrt_mass_au)

    # Perform mass-weighting: mass_scaled_hess = M^{-1/2} * hess * M^{-1/2}
    mass_scaled_hess = mass_scaling_matrix @ hess @ mass_scaling_matrix

    return mass_scaled_hess


def main():
    gtensor_unperturbed = get_gtensor(EPR_DIR / "std.out")
    initial_coord, st, en = get_coord(EPR_DIR / "system.inp")
    number_of_atoms = len(initial_coord)
    number_of_modes, freq_cm, normal_modes_vectors_scaled = get_vibrational_data(FREQ_DIR / "std.out")
    hess = get_hessian(FREQ_DIR / "system.hess")
    masses_amu = get_mass(FREQ_DIR / "system.hess")
    masses_au = PROTON_MASS_AU * masses_amu
    hess_mass_scaled_au = get_mass_scaled_hessian(FREQ_DIR / "system.hess")

    np.save(BASIC_DIR / "gtensor_unperturbed.npy", gtensor_unperturbed)
    np.save(BASIC_DIR / "number_of_atoms.npy", number_of_atoms)
    np.save(BASIC_DIR / "number_of_modes.npy", number_of_modes)
    np.save(BASIC_DIR / "freq_cm.npy", freq_cm)
    np.save(BASIC_DIR / "normal_modes_vectors_scaled.npy", normal_modes_vectors_scaled)
    np.save(BASIC_DIR / "hess.npy", hess)
    np.save(BASIC_DIR / "masses_amu.npy", masses_amu)
    np.save(BASIC_DIR / "masses_au.npy", masses_au)
    np.save(BASIC_DIR / "hess_mass_scaled_au.npy", hess_mass_scaled_au)


if __name__ == "__main__":
    main()

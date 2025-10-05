from pathlib import Path
import shutil
import sys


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


# Change a coord_component of an atom #atom_number by a specified distance in plus or minus direction
# given a coord_block.
# Note that the lowest atom_number is 1
def shift_atom(coord_block, atom_number, coord_component, direction, distance):
    # ORCA coordinates block has the following format:
    # atom_type   x_coord   y_coord  z_coord
    # That's why e.g. x_coord has index "1" while "0" corresponds to atom_type
    match coord_component:
        case "x":
            index = 1
        case "y":
            index = 2
        case "z":
            index = 3
        case _:
            print("Something's wrong with the format")
            sys.exit()

    match direction:
        case "plus":
            delta = abs(distance)
        case "minus":
            delta = -1*abs(distance)
        case _:
            print("must be either plus or minus")
            sys.exit()

    # get the line from coord_block that corresponds to atom_number; split the line afterward;
    # note: atom_number starts with 1 while python indexing starts with 0, hence "- 1" in the expression
    line_components = coord_block[atom_number - 1].split()

    # get the chosen coord_component from the line, convert to float;
    component_to_change = float(line_components[index])

    # change the coordinate
    updated_component = component_to_change + delta

    # convert back to string type with 6 decimals; update the line from coord_block with a new coordinate
    line_components[index] = str("{:0.6f}").format(updated_component)

    # Update the coord block; add some spaces to make it look (supposedly) better.
    # NOTE!!!: must assign a slice of a list to a variable,
    # i.e. using [:], in order to actually create a different object.
    new_coord_block = coord_block[:]
    new_coord_block[atom_number - 1] = "  " + "    ".join(line_components)

    return new_coord_block


# Create a folder structure with the top level directory named top_level (dirs by default). Inside top_level there's
# directories 1,2 ... number_of_atoms, each containing folders x, y and z, that corresponds to atomic coordinates.
# Inside them there's two more folders, called plus and minus, that contain an orca input file which is different from
# original input by a single atom, with its number corresponding to the directory number e.g. ./dirs/1 or ./dirs/24,
# that is displaced in positive (plus) or negative (minus) direction by perturbation_distance.
def create_folder_structure_with_perturbed_inputs(path_to_orca_input_file, perturb_distance_angstrom,
                                                  top_level=Path("dirs")):
    # Get the coordinates block and its relative location in the file from orca input.
    initial_coord, st, en = get_coord(path_to_orca_input_file)
    number_of_atoms = len(initial_coord)

    # Store the part of the input file above and below the coordinates block; it will be the same for all other input
    # files /w perturbed geometries
    with open(path_to_orca_input_file, "r") as f:
        orca_input_file = f.read().splitlines()
    top = orca_input_file[0:st + 1]
    bot = orca_input_file[en:]

    # Delete top-level directory if it exists
    if top_level.exists() and top_level.is_dir():
        shutil.rmtree(top_level)

    # Recreate top-level directory
    top_level.mkdir()

    for i in range(1, number_of_atoms + 1):
        base_folder = top_level / str(i)
        for sub in ['x', 'y', 'z']:
            for inner in ['plus', 'minus']:
                # Create a directory and immediately populate it with the corresponding orca input file with a single
                # perturbed atom
                path = base_folder / sub / inner
                path.mkdir(parents=True)

                perturbed_coord = shift_atom(initial_coord, i, sub, inner, perturb_distance_angstrom)
                modified_input = top + perturbed_coord + bot
                to_write = "\n".join(modified_input)

                path_tmp = path / "system.inp"

                with open(path_tmp, "w") as f:
                    f.write(to_write)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <path_to_orca_input_file> <perturb_distance_angstrom>")
        sys.exit(1)

    create_folder_structure_with_perturbed_inputs(sys.argv[1], float(sys.argv[2]), top_level=Path("dirs"))

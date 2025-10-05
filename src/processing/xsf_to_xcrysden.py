from parse_orca_outputs import get_coord
from config import EPR_DIR, DERIVED_DIR, XSF_DIR
import numpy as np
from typing import List
from default_parameters import MODES_FROM_HEAT_MAPS


def build_coordinates_for_xsf(
    coordinates_from_orca: List[str],
    L_matrix: np.ndarray,
    k: int,
    *,
    value_format: str = "{:.6f}",
) -> List[str]:
    """
    Build list of coordinates extended with eigenvector components.
    """
    N = len(coordinates_from_orca)
    if N == 0:
        raise ValueError("No coordinate lines provided.")

    if L_matrix.ndim != 2:
        raise ValueError("L_matrix must be 2D with shape (3*N, n_modes).")
    if L_matrix.shape[0] != 3 * N:
        raise ValueError(
            f"Row count mismatch: L_matrix has {L_matrix.shape[0]} rows "
            f"but coordinates imply 3*N = {3*N}."
        )

    if not (0 <= k < L_matrix.shape[1]):
        raise IndexError(f"Mode index out of range: got {k}, n_modes = {L_matrix.shape[1]}.")

    vec = L_matrix[:, k].reshape(N, 3)

    out_lines = []
    for n, ln in enumerate(coordinates_from_orca):
        parts = ln.split()
        if len(parts) != 4:
            raise ValueError(f"Line {n+1} does not have exactly 4 fields: {ln!r}")
        vx, vy, vz = vec[n]
        out_lines.append(
            f"{parts[0]} {parts[1]} {parts[2]} {parts[3]} "
            f"{value_format.format(vx)} {value_format.format(vy)} {value_format.format(vz)}"
        )
    return out_lines


def write_xsf(
    coordinates: List[str],
    k: int,
    filename: str | None = None,
) -> None:
    """
    Write annotated coordinates to an XSF file with ATOMS header.
    """
    if filename is None:
        filename = f"normal_mode_{k}.xsf"

    with open(XSF_DIR / filename, "w") as f:
        f.write("ATOMS\n")
        f.write("\n".join(coordinates) + "\n")


import re
from pathlib import Path
from typing import List

def replace_atoms_in_xcrysden(
    xcrysden_in: str | Path,
    coordinates: List[str],
    xcrysden_out: str | Path | None = None,
) -> None:
    """
    Replace the ATOMS block inside the 'set xsfStructure { ... }' Tcl block
    of an .xcrysden script with the provided coordinates lines.

    Parameters
    ----------
    xcrysden_in : str | Path
        Path to input .xcrysden file.
    coordinates : List[str]
        Lines like "C  x y z [extras...]" (no 'ATOMS' header line needed).
    xcrysden_out : str | Path | None
        Where to write the updated script. If None, overwrite input.
    """
    xcrysden_in = Path(xcrysden_in)
    if xcrysden_out is None:
        xcrysden_out = xcrysden_in
    else:
        xcrysden_out = Path(xcrysden_out)

    text = xcrysden_in.read_text()

    # Find the xsfStructure block: set xsfStructure { ... }
    m = re.search(r"(set\s+xsfStructure\s*\{)(.*?)(\n\})", text, flags=re.S)
    if not m:
        raise ValueError("Could not find 'set xsfStructure { ... }' block in the .xcrysden file.")

    block = m.group(2)  # existing content inside braces
    lines = block.splitlines()

    # Locate 'ATOMS' line
    atoms_idx = None
    for i, line in enumerate(lines):
        if line.strip().upper().startswith("ATOMS"):
            atoms_idx = i
            break
    if atoms_idx is None:
        raise ValueError("No 'ATOMS' section found inside xsfStructure block.")

    # Find end of ATOMS section by scanning until a line that isn't an atom line
    end_idx = atoms_idx + 1
    while end_idx < len(lines):
        parts = lines[end_idx].split()
        if len(parts) < 4:
            break
        # Must have 3 numeric columns after the first token
        try:
            float(parts[1]); float(parts[2]); float(parts[3])
        except Exception:
            break
        end_idx += 1

    # Build the replacement ATOMS block (header + your provided lines)
    new_block_lines = ["ATOMS"] + coordinates

    # Splice in the new atom lines
    new_lines = lines[:atoms_idx] + new_block_lines + lines[end_idx:]

    # Reassemble the file
    new_block = "\n".join(new_lines)
    new_text = text[:m.start(2)] + new_block + text[m.end(2):]

    xcrysden_out.write_text(new_text)



def main():
    coord, _, _ = get_coord(EPR_DIR / "system.inp")
    normal_modes_vectors_unscaled = np.load(DERIVED_DIR / "normal_modes_vectors_unscaled.npy")[:, 6:]

    list_of_modes = MODES_FROM_HEAT_MAPS

    for k in list_of_modes:
        coordinates_for_xsf = build_coordinates_for_xsf(coord, normal_modes_vectors_unscaled, k)
        write_xsf(coordinates_for_xsf, k)
        replace_atoms_in_xcrysden(
            xcrysden_in=XSF_DIR / "normal_mode_baseline.xcrysden",
            coordinates=coordinates_for_xsf,
            xcrysden_out=XSF_DIR / f"normal_mode_{k}_replaced.xcrysden",  # or None to overwrite
        )


if __name__ == "__main__":
    main()

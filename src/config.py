from pathlib import Path

# Base project root (assumes config.py is in src/)
# Switch between systems here
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "VOPc_PBE"
# DATA_DIR = ROOT_DIR / "data" / "VOPc_PBE0"
# DATA_DIR = ROOT_DIR / "data" / "VOPc_B3LYP"
# DATA_DIR = ROOT_DIR / "data" / "VOPcOH8"
# DATA_DIR = ROOT_DIR / "data" / "VOPcOH8_new_script"

SHARED_DIR = ROOT_DIR / "data" / "shared"
SHARED_PLOTS_DIR = SHARED_DIR / "plots"

# Raw input folders
RAW_DIR = DATA_DIR / "raw_from_cluster"
FREQ_DIR = RAW_DIR / "freq"
EPR_DIR = RAW_DIR / "epr"
SECOND_DERIVATIVE_DIR = RAW_DIR / "second_derivatives"
FIRST_DERIVATIVE_DIR = RAW_DIR / "first_derivatives"

# HPS A tensor
EPR_A_DIR = RAW_DIR / "epr_A"
FREQ_A_DIR = RAW_DIR / "freq_A"
SECOND_DERIVATIVE_A_DIR = RAW_DIR / "second_derivatives_A"
FIRST_DERIVATIVE_A_DIR = RAW_DIR / "first_derivatives_A"

# Processed data
PROCESSED_DIR = DATA_DIR / "processed"
BASIC_DIR = PROCESSED_DIR / "basic"
DERIVED_DIR = PROCESSED_DIR / "derived"
ALL_A_DIR = PROCESSED_DIR / "all_A"

# Dynamics results
DYNAMICS_DIR = DATA_DIR / "dynamics"
REDFIELD_DIR = DYNAMICS_DIR / "redfield"
LINDBLAD_DIR = DYNAMICS_DIR / "lindblad"

# Plots
PLOTS_DIR = DATA_DIR / "plots"

# xsf files for forces arrow plots, to be used by XCrysDen
XSF_DIR = DATA_DIR / "xsf"

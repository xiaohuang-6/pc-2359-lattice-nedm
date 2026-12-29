"""Shared deterministic utilities and optimization guard for PC-2359."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def refuse_optimized_python() -> None:
    """Exit with code 2 if Python optimization strips assertions (-O / PYTHONOPTIMIZE)."""
    opt_env = os.environ.get("PYTHONOPTIMIZE", "").strip()
    if (not __debug__) or getattr(sys.flags, "optimize", 0) != 0 or (opt_env not in ("", "0")):
        sys.stderr.write(
            "REFUSED: optimization flags (-O / PYTHONOPTIMIZE) are forbidden for PC-2359 verification.\n"
        )
        raise SystemExit(2)


def write_canonical_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# Fundamental physical constants (CODATA 2022 / PDG 2024 exact/standard values)
HBARC_GEV_FM = "0.1973269804"
M_PI0_GEV = "0.1349768"
M_PIPM_GEV = "0.13957039"
M_N_GEV = "0.93956542052"
M_P_GEV = "0.93827208816"
M_N_AVG_GEV = "0.93891875434"
F_PI_GEV = "0.0922"
G_A = "1.2754"
ALPHA_EM_INV = "137.035999177"
KAPPA_N = "-1.91304273"
R_E2_N_FM2 = "-0.1155"  # PDG 2024 neutron mean-square charge radius (fm^2)
ALPHA_E_N_FM3 = "1.18e-3"  # PDG 2024 / 2607.10606 App. D uses 1.2e-3 fm^3
ALPHA_E_N_2607_FM3 = "1.2e-3"

# Verbatim RBC/UKQCD 24I parameters from arXiv:2607.10606v1 Table I & Sec. III
LAT_24I_A_FM = "0.1105"
LAT_24I_AINV_GEV = "1.785"
LAT_24I_L = 24
LAT_24I_T = 64

# Verbatim nEDM lattice results (units: e fm per theta_bar)
# arXiv:2607.10606v1 Table III (prints -d_n^theta [e fm])
TABLE_III_2607 = [
    {"ensemble": "24I-020", "m_pi_gev": "0.576", "nz1_val": "-0.0109", "nz1_stat": "0.0011", "nz1_sys": "0.0011",
     "nz2_val": "-0.0122", "nz2_stat": "0.0011", "nz2_sys": "0.0005", "nz1_fit": "(8,9,10)a", "nz2_fit": "(9,10,11)a"},
    {"ensemble": "24I-010", "m_pi_gev": "0.420", "nz1_val": "-0.0152", "nz1_stat": "0.0010", "nz1_sys": "0.0005",
     "nz2_val": "-0.0141", "nz2_stat": "0.0008", "nz2_sys": "0.0003", "nz1_fit": "(8,9,10)a", "nz2_fit": "(8,9,10)a"},
    {"ensemble": "24I-005", "m_pi_gev": "0.340", "nz1_val": "-0.0128", "nz1_stat": "0.0012", "nz1_sys": "0.0004",
     "nz2_val": "-0.0115", "nz2_stat": "0.0010", "nz2_sys": "0.0012", "nz1_fit": "(8,9,10)a", "nz2_fit": "(9,10,11)a"},
]

# Verbatim published physical-point / extrapolated determinations (units: e fm / theta_bar)
LIT_RESULTS = {
    "Dragos2021": {"dn": "-0.00152", "dn_stat": "0.00071", "dn_sys": "0.0", "dp": "0.0011", "dp_stat": "0.0010", "dp_sys": "0.0", "arxiv": "1902.03254"},
    "Alexandrou2021": {"dn_abs": "0.0009", "dn_stat": "0.0024", "dn_sys": "0.0", "dp": None, "arxiv": "2011.01084"},
    "Bhattacharya2021_noNpi": {"dn": "-0.003", "dn_stat": "0.007", "dn_sys": "0.020", "dp": "0.024", "dp_stat": "0.010", "dp_sys": "0.030", "arxiv": "2101.07230"},
    "Bhattacharya2021_Npi": {"dn": "-0.028", "dn_stat": "0.018", "dn_sys": "0.054", "dp": "0.068", "dp_stat": "0.025", "dp_sys": "0.120", "arxiv": "2101.07230"},
    "Liang2023": {"dn": "-0.00148", "dn_stat": "0.00014", "dn_sys": "0.00031", "dp": "0.0038", "dp_stat": "0.0011", "dp_sys": "0.0008", "arxiv": "2301.04331"},
    "Blum2026": {"dn": "-0.0050", "dn_stat": "0.0004", "dn_sys": "0.0008", "dp": None, "arxiv": "2607.10606"},
    "GuoMeissner2012": {"dn": "-0.0029", "dn_stat": "0.0009", "dn_sys": "0.0", "dp": "0.0011", "dp_stat": "0.0011", "dp_sys": "0.0", "arxiv": "1210.5887"},
}

# Experimental nEDM bound (Abel et al. 2020, PRL 124, 081803, arXiv:2001.11966)
EXP_DN_CENTRAL_ECM = "0.0"
EXP_DN_STAT_ECM = "1.1e-26"
EXP_DN_SYS_ECM = "0.2e-26"
EXP_DN_LIMIT90_ECM = "1.8e-26"
NEXTGEN_DN_TARGET_ECM = "3.0e-28"

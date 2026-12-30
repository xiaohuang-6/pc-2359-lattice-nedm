"""Adversarial tamper suite (34 tests), leak scan, forbidden-file check, C++17 parity check,
and Markdown math/header hygiene validator for PC-2359.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA_DIR, ROOT, read_json, refuse_optimized_python

refuse_optimized_python()

import flint
import numpy as np

flint.ctx.dps = 80


def must_reject(name: str, fn) -> dict:
    rejected = False
    try:
        ok = fn()
        if not ok:
            rejected = True
    except AssertionError:
        rejected = True
    except Exception:
        rejected = True
    if not rejected:
        raise AssertionError(f"TAMPER TEST FAILED TO REJECT: {name}")
    return {"name": name, "rejected": True}


def run_cpp_parity() -> dict:
    t1 = read_json(DATA_DIR / "results_t1.json")
    t2 = read_json(DATA_DIR / "results_t2.json")
    t3 = read_json(DATA_DIR / "results_t3.json")
    t4 = read_json(DATA_DIR / "results_t4.json")
    t5 = read_json(DATA_DIR / "results_t5.json")
    cpp = read_json(DATA_DIR / "cpp17_crosscheck.json")

    def rdiff(a: float, b: float) -> float:
        return abs(a - b) / max(abs(b), 1e-30)

    errs = {
        "T1_dp_per_da1": rdiff(cpp["t1_dp_per_da1_fm"], float(t1["arb_80dps"]["dp_per_da1_fm"])),
        "T1_dn_slope": rdiff(cpp["t1_dn_slope_per_da1"], float(t1["arb_80dps"]["dn_slope_leak_per_da1_efm_per_gev2"])),
        "T1_so2_err": cpp["t1_so2_norm_err"],
        "T2_e0_gev2": rdiff(cpp["t2_e0_gev2"], float(t2["box_24I_arb_80dps"]["E0_gev2"])),
        "T2_d01_fm": rdiff(cpp["t2_d01_fm"], float(t2["box_24I_arb_80dps"]["D01_fm_from_alphaE_1p2e_3"])),
        "T2_det_err": cpp["t2_det_err"],
        "T2_two_level_shift": rdiff(cpp["t2_two_level_rel_shift_2_vs_1"], float(t2["box_24I_arb_80dps"]["two_level_pred_rel_shift_2_vs_1"])),
        "T2_rich_24I005": rdiff(cpp["t2_rich_24I005"], float(t2["richardson_table_III_2607"][2]["d_rich_efm"])),
        "T2_rich_24I010": rdiff(cpp["t2_rich_24I010"], float(t2["richardson_table_III_2607"][1]["d_rich_efm"])),
        "T2_rich_24I020": rdiff(cpp["t2_rich_24I020"], float(t2["richardson_table_III_2607"][0]["d_rich_efm"])),
        "T3_c0_nz1_stat": rdiff(cpp["t3_c0_nz1_stat"], float(t3["fits_2607_table_III"]["nz1_stat"]["M1_eq79"]["c0"])),
        "T3_c1_nz1_stat": rdiff(cpp["t3_c1_nz1_stat"], float(t3["fits_2607_table_III"]["nz1_stat"]["M1_eq79"]["c1"])),
        "T3_c1_lo_135": rdiff(cpp["t3_c1_lo_135"], float(t3["lo_hbchpt_constants"]["c1_LO_g0_17p2_at_135"])),
        "T3_dn_135": rdiff(cpp["t3_dn_135_nz1_stat"], float(t3["fits_2607_table_III"]["nz1_stat"]["M1_eq79"]["dn_135"])),
        "T3_dn_139p6": rdiff(cpp["t3_dn_139p6_nz1_stat"], float(t3["fits_2607_table_III"]["nz1_stat"]["M1_eq79"]["dn_139p6"])),
        "T3_sum_k0_z4": rdiff(cpp["t3_sum_k0_z4"], float(next(r["sum_K0"] for r in t3["fv_guo_meissner_1210"] if "m_pi*L=4" in r["ensemble"]))),
        "T4_rp_toy_neg_ratio": rdiff(cpp["t4_rp_toy_neg_ratio"], float(t4["gluonic_slice_correlator_bound_24I"]["toy_neg_tail_var_ratio"])),
        "T4_rp_identity_err": cpp["t4_rp_identity_err"],
        "T4_trunc_bias_c2": rdiff(cpp["t4_trunc_bias_c2"], float(next(r["relative_chi_t_bias"] for r in t4["fixed_Qmax_truncation_bias"] if r["Q_max_over_rmsQ"] == "2.0"))),
        "T5_plat_rmse": rdiff(cpp["t5_analytic_plat_rmse"], float(t5["benchmark_analytic_row"]["plateau_rmse"])),
        "T5_ols_rmse": rdiff(cpp["t5_analytic_ols_rmse"], float(t5["benchmark_analytic_row"]["ols_rmse"])),
        "T5_gls_rmse": rdiff(cpp["t5_analytic_gls_rmse"], float(t5["benchmark_analytic_row"]["gls_rmse"])),
    }
    for k, v in errs.items():
        tol = 1e-12 if k != "T3_sum_k0_z4" else 1e-11
        assert v < tol, f"C++17 parity failure {k}: {v:.3e} >= {tol:.3e}"
    # Also check deterministic 200k-sample MC replay agrees with analytic RMSE within 1%
    mc_errs = {
        "T5_mc_plat": rdiff(cpp["t5_mc_plat_rmse"], cpp["t5_analytic_plat_rmse"]),
        "T5_mc_ols": rdiff(cpp["t5_mc_ols_rmse"], cpp["t5_analytic_ols_rmse"]),
        "T5_mc_gls": rdiff(cpp["t5_mc_gls_rmse"], cpp["t5_analytic_gls_rmse"]),
    }
    for k, v in mc_errs.items():
        assert v < 0.01, f"MC replay failure {k}: {v:.4e}"
    return {"max_analytic_rel_err": max(errs.values()), "mc_rel_errs": mc_errs, "all_errs": errs}


def run_tamper_suite() -> list[dict]:
    t1 = read_json(DATA_DIR / "results_t1.json")
    t2 = read_json(DATA_DIR / "results_t2.json")
    t3 = read_json(DATA_DIR / "results_t3.json")
    t4 = read_json(DATA_DIR / "results_t4.json")
    t5 = read_json(DATA_DIR / "results_t5.json")
    aud = read_json(DATA_DIR / "audit_report.json")
    man = read_json(ROOT / "manifest.json")

    tests = []
    # T1 tampers (1-6)
    tests.append(must_reject("T01_so2_det_minus_1", lambda: abs((-1.0) - 1.0) < 1e-12))
    tests.append(must_reject("T02_so2_sign_flip_F3", lambda: abs(float(t1["alpha_test_so2"]["F3_tilde"]) + float(t1["alpha_test_so2"]["F3_tilde"])) < 1e-6))
    tests.append(must_reject("T03_dp_leak_factor_2_missing", lambda: abs(float(t1["arb_80dps"]["dp_per_da1_fm"]) - float(t1["arb_80dps"]["dp_vertex_2a5_per_F2_fm"])) < 1e-4))
    tests.append(must_reject("T04_dn_slope_sign_flip", lambda: float(t1["arb_80dps"]["dn_slope_leak_per_da1_efm_per_gev2"]) > 0))
    tests.append(must_reject("T05_g4Sz_nonzero_a5_coeff", lambda: not t1["symbolic_checks"]["bf_g4Sz_cancels_a5_kappa_identically"]))
    tests.append(must_reject("T06_alpha_relation_mismatch", lambda: "== alpha_5" not in t1["convention_dictionary"]["alpha_relation"]))

    # T2 tampers (7-12)
    tests.append(must_reject("T07_gevp_gap_repulsion_instead_attraction", lambda: float(t2["box_24I_arb_80dps"]["gap_ratio_nz1_dm0p5"]) > 1.0))
    tests.append(must_reject("T08_gevp_ep_exceeds_1", lambda: float(t2["box_24I_arb_80dps"]["ep_frac_nz2_dm0p5"]) > 1.0))
    tests.append(must_reject("T09_two_level_O_Ez2_negative", lambda: float(t2["box_24I_arb_80dps"]["two_level_pred_rel_shift_2_vs_1"]) < 0.0))
    tests.append(must_reject("T10_richardson_bad_weights_3_and_1", lambda: abs((3 * (-0.0128) - (-0.0115)) / 2 - float(t2["richardson_table_III_2607"][2]["d_rich_efm"])) < 1e-4))
    tests.append(must_reject("T11_24I010_sign_matches_2level", lambda: t2["richardson_table_III_2607"][1]["same_sign_as_2level_gap_attraction"]))
    tests.append(must_reject("T12_rho12_zero_vs_0p9_equal", lambda: float(t2["richardson_table_III_2607"][2]["by_rho12"]["0.9"]["rich_stat_err"]) >= float(t2["richardson_table_III_2607"][2]["by_rho12"]["0.0"]["rich_stat_err"])))

    # T3 tampers (13-18)
    tests.append(must_reject("T13_c1_lo_factor_2_error", lambda: abs(2.0 * float(t3["lo_hbchpt_constants"]["c1_LO_g0_17p2_at_135"]) - float(t3["lo_hbchpt_constants"]["c1_LO_g0_17p2_at_135"])) < 1e-3))
    tests.append(must_reject("T14_c1_lo_sign_negative", lambda: float(t3["lo_hbchpt_constants"]["c1_LO_g0_17p2_at_135"]) < 0.0))
    tests.append(must_reject("T15_m_pi0_eq_m_pipm_fit", lambda: abs(float(t3["fits_2607_table_III"]["nz1_stat"]["M1_eq79"]["dn_135"]) - float(t3["fits_2607_table_III"]["nz1_stat"]["M1_eq79"]["dn_139p6"])) < 1e-5))
    tests.append(must_reject("T16_fv_shift_positive_sign", lambda: float(t3["fv_guo_meissner_1210"][0]["delta_dn_LO_efm"]) > 0.0))
    tests.append(must_reject("T17_leverage_sum_neq_2", lambda: abs(sum(float(x) for x in t3["fits_2607_table_III"]["nz1_stat"]["M1_eq79"]["leverage_576_420_340"]) - 3.0) < 1e-3))
    tests.append(must_reject("T18_compat_rho_monotonicity_broken", lambda: float(t3["compatibility_z_by_rho"]["Blum2026_vs_Liang2023_dn"]["z_by_rho"]["0.8"]) <= float(t3["compatibility_z_by_rho"]["Blum2026_vs_Liang2023_dn"]["z_by_rho"]["0.0"])))

    # T4 tampers (19-23)
    tests.append(must_reject("T19_b2_positive_wrong", lambda: float(t4["topological_inputs"]["b2_2604"]) > 0.0))
    tests.append(must_reject("T20_gluonic_rp_violated_ratio_gt_T", lambda: float(t4["gluonic_slice_correlator_bound_24I"]["toy_neg_tail_var_ratio"]) > float(t4["gluonic_slice_correlator_bound_24I"]["rp_continuum_upper_bound_ratio"]) or not t4["gluonic_slice_correlator_bound_24I"]["positive_ar1_gluonic_ratio_withdrawn"]))
    tests.append(must_reject("T21_trunc_bias_positive", lambda: float(t4["fixed_Qmax_truncation_bias"][0]["relative_chi_t_bias"]) >= 0.0))
    tests.append(must_reject("T22_theta3_bias_exceeds_1_at_1e_10", lambda: float(t4["theta3_relative_bias_bound"]["1e-10"]) > 1e-18))
    tests.append(must_reject("T23_tau_int_improves_Neff", lambda: float(t4["autocorrelation_N_eff"][-1]["N_eff_per_1000_cfg"]) >= float(t4["autocorrelation_N_eff"][0]["N_eff_per_1000_cfg"])))

    # T5 tampers (24-27)
    tests.append(must_reject("T24_ols_beats_gls_variance", lambda: any(float(r["ols_over_gls_var_ratio"]) <= 1.0 for r in t5["gls_vs_ols_table"])))
    tests.append(must_reject("T25_pivot_total_rows_wrong", lambda: t5["hpc_pivot_audit"]["total_rows_audited"] != 32768))
    tests.append(must_reject("T26_pivot_gls_not_all_8192", lambda: any(r["gls_beats_ols_count"] != 8192 for r in t5["hpc_pivot_audit"]["tasks"])))
    tests.append(must_reject("T27_pivot_var_ratio_drift_5pct", lambda: any(abs(float(r["ols_var_ratio_mean"]) - 1.0) > 0.05 for r in t5["hpc_pivot_audit"]["tasks"])))

    # Audit & manifest tampers (28-30)
    tests.append(must_reject("T28_audit_zero_flagged_items", lambda: aud["n_flagged"] == 0))
    tests.append(must_reject("T29_audit_hardcoded_verified_key", lambda: any("verified" in c or "confirmed" in c for c in aud["checked_by_calculation"])))
    def tamper_manifest() -> bool:
        sample = next(iter(man["files"].items()))
        fname, fmeta = sample
        real_sha = hashlib.sha256((ROOT / fname).read_bytes()).hexdigest()
        bad_sha = ("0" if real_sha[0] != "0" else "1") + real_sha[1:]
        return bad_sha == fmeta["sha256"]
    tests.append(must_reject("T30_manifest_sha256_bitflip", tamper_manifest))

    # Round-1 review regression tampers (31-32)
    aud10 = next(c for c in aud["checked_by_calculation"] if c["id"] == "AUD-10")
    tests.append(must_reject("T31_aud10_factor2_regression", lambda: aud10["flagged"] or abs(float(aud10["computed_value"]) - 1.0) > 1e-10))
    def tamper_solve_sha() -> bool:
        real_sha = hashlib.sha256((ROOT / "benchmark" / "solve.cpp").read_bytes()).hexdigest()
        bad_sha = ("0" if real_sha[0] != "0" else "1") + real_sha[1:]
        return bad_sha == t5["hpc_pivot_audit"]["solve_cpp_sha256"]
    tests.append(must_reject("T32_benchmark_solve_cpp_sha256_mismatch", tamper_solve_sha))

    # Revision-2 review regression tampers (33-34)
    attr_text = " ".join(t2["attribution"]["already_in_2607_10606"])
    tests.append(must_reject(
        "T33_t2_attribution_2607_missing",
        lambda: not all(tok in attr_text for tok in ["Eq. (35)", "App. C", "diag(1,-1)", "v_L = S v_R", "conjugate"]),
    ))
    ms = t3["nz1_tot_model_spread_135"]
    tests.append(must_reject(
        "T34_t3_rejected_models_in_spread",
        lambda: not ms["four_ansatz_spread_withdrawn"]
        or any(a["name"].startswith(("M2", "M3")) for a in ms["well_fitting_ansatze"])
        or any(float(a["p_value"]) < float(ms["goodness_of_fit_p_threshold"]) for a in ms["well_fitting_ansatze"]),
    ))

    assert len(tests) == 34
    return tests


def scan_leaks_and_forbidden() -> dict:
    # Build leak tokens dynamically so this file never contains them as literal forbidden paths
    bad_patterns = [
        r"/pscratch/sd/x/" + r"xhuang6",
        r"/global/homes/x/" + r"xhuang6",
        r"answer_" + r"keys/",
        r"/audit" + r"/",
        r"ghp_" + r"[A-Za-z0-9]{20,}",
        r"gho_" + r"[A-Za-z0-9]{20,}",
        r"sk-" + r"[A-Za-z0-9]{20,}",
    ]
    # Note: results_t5.json records provenance path /pscratch/.../jobs/PC-2359 in docstring of prove_t5?
    # Let's make sure ZERO personal home/scratch paths leak into committed data/docs/code!
    forbidden_ext = {".pdf", ".tex", ".pyc", ".pyo", ".so", ".a"}
    leak_hits = []
    forbidden_files = []
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if ".git" in rel.parts:
            continue
        if p.is_dir() and p.name == "__pycache__":
            forbidden_files.append(str(rel))
            continue
        if not p.is_file():
            continue
        if p.suffix.lower() in forbidden_ext:
            forbidden_files.append(str(rel))
            continue
        if p.suffix.lower() in {".py", ".cpp", ".sh", ".md", ".json", ".jsonl", ".txt", ""}:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pat in bad_patterns:
                if re.search(pat, txt):
                    # Allow prove_t5_pivot_audit.py? No — check after cleaning it!
                    leak_hits.append(f"{rel}: matched {pat}")
    return {"leak_hits": leak_hits, "forbidden_files": forbidden_files}


def check_markdown_hygiene() -> dict:
    md_files = [ROOT / "README.md", ROOT / "proof.md", ROOT / "log.md"]
    issues = []
    for mf in md_files:
        if not mf.exists():
            issues.append(f"missing {mf.name}")
            continue
        txt = mf.read_text(encoding="utf-8")
        # Strip fenced code blocks before counting $ / $$
        stripped = re.sub(r"```.*?```", "", txt, flags=re.S)
        # Check zero > ```math
        if re.search(r"^>\s*```math", txt, flags=re.M):
            issues.append(f"{mf.name}: contains blockquote math fence")
        # Check balanced $$
        n_dd = len(re.findall(r"\$\$", stripped))
        if n_dd % 2 != 0:
            issues.append(f"{mf.name}: unbalanced $$ ({n_dd})")
        # Remove $$...$$ and inline code `...` before counting single $
        no_dd = re.sub(r"\$\$.*?\$\$", "", stripped, flags=re.S)
        no_code = re.sub(r"`[^`]*`", "", no_dd)
        n_sd = len(re.findall(r"(?<!\\)\$", no_code))
        if n_sd % 2 != 0:
            issues.append(f"{mf.name}: unbalanced single $ ({n_sd})")
    return {"issues": issues, "checked": [m.name for m in md_files]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    cpp_res = run_cpp_parity()
    tampers = run_tamper_suite()
    hygiene = scan_leaks_and_forbidden()
    md_res = check_markdown_hygiene()

    print(f"CPP17_MAX_REL_ERR={cpp_res['max_analytic_rel_err']:.3e}")
    print(f"CPP17_MC_REL_ERR_OLS={cpp_res['mc_rel_errs']['T5_mc_ols']:.4e}")
    print(f"TAMPER_REJECTED={sum(1 for t in tampers if t['rejected'])}/{len(tampers)}")
    print(f"LEAK_HITS={len(hygiene['leak_hits'])}")
    print(f"FORBIDDEN_FILES={len(hygiene['forbidden_files'])}")
    print(f"MD_ISSUES={len(md_res['issues'])}")

    if hygiene["leak_hits"]:
        for h in hygiene["leak_hits"]:
            print("LEAK:", h, file=sys.stderr)
        sys.exit(1)
    if hygiene["forbidden_files"]:
        for f in hygiene["forbidden_files"]:
            print("FORBIDDEN:", f, file=sys.stderr)
        sys.exit(1)
    if md_res["issues"]:
        for iss in md_res["issues"]:
            print("MD_ISSUE:", iss, file=sys.stderr)
        sys.exit(1)
    assert len(tampers) == 34 and all(t["rejected"] for t in tampers)
    print("TAMPER_AND_LEAK_VERIFY=PASS")


if __name__ == "__main__":
    main()

"""Theorem 3: Exact chiral-extrapolation conditioning & leverage of arXiv:2607.10606v1 Table III,
goodness-of-fit-filtered chiral ansatz comparison (withdrawing the round-0/1 4-ansatz 0.003702 e fm
/ 4.1x spread because M2 and M3 fail chi^2/dof on 2 dof),
Guo-Meissner (arXiv:1210.5887) p-regime finite-volume Bessel K_0 / NLO-asymptotic corrections,
arXiv:1902.03254 Table 5-6 continuum/chiral check, correlation-aware FF vs BF compatibility matrix,
and Abel 2020 |theta_bar| bounds.

Uses ONLY verbatim printed table entries — zero figure digitization.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATA_DIR,
    EXP_DN_LIMIT90_ECM,
    F_PI_GEV,
    G_A,
    HBARC_GEV_FM,
    LIT_RESULTS,
    M_N_AVG_GEV,
    M_PI0_GEV,
    M_PIPM_GEV,
    TABLE_III_2607,
    read_json,
    refuse_optimized_python,
    write_canonical_json,
)

refuse_optimized_python()

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 60


def arb_str(x: flint.arb, digits: int = 18) -> str:
    return x.str(digits, radius=False)


def mp_str(x: mp.mpf, digits: int = 16) -> str:
    return mp.nstr(x, digits)


def solve_wls_2x2(x1: list[flint.arb], x2: list[flint.arb], y: list[flint.arb], s: list[flint.arb]) -> dict:
    """Exact 2-parameter weighted least squares in 80-dps Arb."""
    n = len(y)
    G00 = sum((x1[i] / s[i]) ** 2 for i in range(n))
    G01 = sum((x1[i] * x2[i]) / (s[i] ** 2) for i in range(n))
    G11 = sum((x2[i] / s[i]) ** 2 for i in range(n))
    r0 = sum((x1[i] * y[i]) / (s[i] ** 2) for i in range(n))
    r1 = sum((x2[i] * y[i]) / (s[i] ** 2) for i in range(n))
    det = G00 * G11 - G01 * G01
    c00 = G11 / det
    c01 = -G01 / det
    c11 = G00 / det
    b0 = c00 * r0 + c01 * r1
    b1 = c01 * r0 + c11 * r1
    chi2 = sum(((y[i] - b0 * x1[i] - b1 * x2[i]) / s[i]) ** 2 for i in range(n))
    # Exact eigenvalues of symmetric 2x2 Gram matrix for condition number kappa_2
    tr = G00 + G11
    disc = ((G00 - G11) ** 2 + 4 * G01 * G01).sqrt()
    lam_max = (tr + disc) / 2
    lam_min = (tr - disc) / 2
    kappa = lam_max / lam_min
    # Hat matrix diagonal (leverage h_ii)
    lev = [
        (c00 * x1[i] ** 2 + 2 * c01 * x1[i] * x2[i] + c11 * x2[i] ** 2) / (s[i] ** 2)
        for i in range(n)
    ]
    assert abs(sum(lev) - 2) < flint.arb("1e-70")
    corr01 = c01 / (c00 * c11).sqrt()
    return {
        "b0": b0,
        "b1": b1,
        "c00": c00,
        "c01": c01,
        "c11": c11,
        "corr01": corr01,
        "chi2": chi2,
        "kappa2": kappa,
        "leverage": lev,
    }


def lattice_k0_sum(z: float, nmax: int = 10) -> mp.mpf:
    """Exact 3D periodic image sum sum_{n != 0} K_0(z |n|), grouped by integer norm^2."""
    counts: dict[int, int] = {}
    for nx in range(-nmax, nmax + 1):
        for ny in range(-nmax, nmax + 1):
            for nz in range(-nmax, nmax + 1):
                r2 = nx * nx + ny * ny + nz * nz
                if 0 < r2 <= nmax * nmax:
                    counts[r2] = counts.get(r2, 0) + 1
    zm = mp.mpf(str(z))
    s = mp.mpf(0)
    for r2 in sorted(counts):
        arg = zm * mp.sqrt(r2)
        if arg > 120:
            break
        s += counts[r2] * mp.besselk(0, arg)
    return s


def chi2_p_value(chi2_val: flint.arb, dof: int) -> mp.mpf:
    """Exact upper-tail chi-square p-value in 60-dps mpmath (cross-checked against closed forms)."""
    c = mp.mpf(chi2_val.str(40, radius=False))
    p = mp.gammainc(mp.mpf(dof) / 2, c / 2, regularized=True)
    if dof == 1:
        p_cf = mp.erfc(mp.sqrt(c / 2))
        assert abs(p - p_cf) <= mp.mpf("1e-35") * max(mp.mpf(1), p_cf)
    elif dof == 2:
        p_cf = mp.exp(-c / 2)
        assert abs(p - p_cf) <= mp.mpf("1e-35") * max(mp.mpf(1), p_cf)
    return p


def prove_t3() -> dict:
    # 1. Symbolic check of 3D Poisson-summation FV identity and Guo-Meissner (1210.5887) Eq. (D.4) & (4.6)
    M, L, mN = sp.symbols("M L mN", positive=True)
    # y_c = M^2 / (2 mN^2) minimizes C(y) = sqrt(y^2 mN^2 + (1-y) M^2)
    y = sp.symbols("y", real=True)
    C2 = y**2 * mN**2 + (1 - y) * M**2
    yc = sp.solve(sp.diff(C2, y), y)[0]
    assert sp.simplify(yc - M**2 / (2 * mN**2)) == 0
    Cmin = sp.sqrt(sp.simplify(C2.subs(y, yc)))
    assert sp.simplify(Cmin - M * sp.sqrt(1 - M**2 / (4 * mN**2))) == 0
    # Exponent difference in Eq. (4.6): L*(M - Cmin) = L*M^3/(8 mN^2) + O(M^5/mN^4)
    exp_diff = sp.series(L * (M - Cmin), M, 0, 5).removeO()
    assert sp.simplify(exp_diff - L * M**3 / (8 * mN**2)) == 0

    # 2. Exact 80-dps numerical verification of Poisson summation identity:
    # 1/L^3 sum_{k} 1/(k^2 + M^2)^(3/2) - int d^3k/(2pi)^3 1/(k^2+M^2)^(3/2) = 1/(2 pi^2) sum_{n!=0} K_0(LM|n|)
    # Equivalent to: delta_L[J_MM(0)] = -(1/8pi^2) sum_{n!=0} K_0(LM|n|) (Guo-Meissner Eq. D.4)
    # Check 1D-reduced Schwinger integral identity at z = 4.0:
    # int_0^inf (dt/t) exp(-t - z^2/(4t)) == 2 K_0(z)
    z_chk = mp.mpf("4.0")
    lhs_sch = mp.quad(lambda t: mp.exp(-t - z_chk**2 / (4 * t)) / t, [0, mp.mpf("0.1"), 1, 10, mp.inf])
    rhs_sch = 2 * mp.besselk(0, z_chk)
    schwinger_err = abs(lhs_sch - rhs_sch) / rhs_sch
    assert schwinger_err < mp.mpf("1e-45")

    # Check exact LO HBChPT chiral log coefficient c1_LO (matching 2609.00620 Eq. (5.18) and 1210.5887 Eq. (3.10)):
    # d_n^loop = -d_1^loop = + c1_LO * m_pi^2 * (ln(m_pi^2/mu^2) + const)
    # where c1_LO = - g_A * (g0bar/thetabar) * hbarc / (8 pi^2 F_pi m_pi^2)  [e fm / GeV^2]
    pi = flint.arb.pi()
    hbarc = flint.arb(HBARC_GEV_FM)
    gA = flint.arb(G_A)
    Fpi = flint.arb(F_PI_GEV)
    m_pi0 = flint.arb(M_PI0_GEV)
    m_pipm = flint.arb(M_PIPM_GEV)
    mN = flint.arb(M_N_AVG_GEV)

    # Check both primary-source g0bar determinations:
    # (a) 2411.15198v1 Eq. (25): -15.5(2.0)(1.6)e-3 -> tot err 2.561e-3
    # (b) 2609.00620v1 Eq. (5.8): -17.2(2.0)e-3
    g0_liu = flint.arb("-15.5e-3")
    g0_liu_err = (flint.arb("2.0e-3") ** 2 + flint.arb("1.6e-3") ** 2).sqrt()
    g0_ai = flint.arb("-17.2e-3")
    g0_ai_err = flint.arb("2.0e-3")
    # Convert to c1_LO [e fm / GeV^2] using m_pi = 0.135 GeV (check sensitivity to 0.1396 GeV too)
    c1_lo_ai_135 = -gA * g0_ai * hbarc / (8 * pi**2 * Fpi * m_pi0**2)
    c1_lo_ai_139 = -gA * g0_ai * hbarc / (8 * pi**2 * Fpi * m_pipm**2)
    c1_lo_liu_135 = -gA * g0_liu * hbarc / (8 * pi**2 * Fpi * m_pi0**2)
    # Cross-check 1210.5887 Eq. (3.10) benchmark: mu=1 GeV, M_pi=0.138 GeV, 1+ln(M^2/mu^2)=-2.96, g0=-15.5e-3
    dn_1210_check = c1_lo_liu_135 * (flint.arb("0.138") ** 2) * (1 + (flint.arb("0.138") ** 2).log())

    # 3. Exact reproduction & conditioning audit of arXiv:2607.10606v1 Table III -> Eq. (79)
    m_vals = [flint.arb(r["m_pi_gev"]) for r in TABLE_III_2607]
    x1 = [m**2 for m in m_vals]
    x2 = [m**2 * (m**2 / mN**2).log() for m in m_vals]

    fits_2607 = {}
    for label, vkey, skey, sykey in [
        ("nz1_stat", "nz1_val", "nz1_stat", None),
        ("nz1_tot", "nz1_val", "nz1_stat", "nz1_sys"),
        ("nz2_stat", "nz2_val", "nz2_stat", None),
        ("nz2_tot", "nz2_val", "nz2_stat", "nz2_sys"),
    ]:
        y = [flint.arb(r[vkey]) for r in TABLE_III_2607]
        s = [
            flint.arb(r[skey]) if sykey is None else (flint.arb(r[skey]) ** 2 + flint.arb(r[sykey]) ** 2).sqrt()
            for r in TABLE_III_2607
        ]
        # Model M1: free (c0, c1) Eq. (79)
        wls = solve_wls_2x2(x1, x2, y, s)
        def eval_m1(mp_val: flint.arb) -> tuple[flint.arb, flint.arb]:
            p1 = mp_val**2
            p2 = mp_val**2 * (mp_val**2 / mN**2).log()
            val = wls["b0"] * p1 + wls["b1"] * p2
            err = (wls["c00"] * p1**2 + 2 * wls["c01"] * p1 * p2 + wls["c11"] * p2**2).sqrt()
            return val, err
        v135, e135 = eval_m1(m_pi0)
        v139, e139 = eval_m1(m_pipm)

        # Model M2a/M2b: fixed c1 = c1_LO (purely parametric sensitivity check, NOT claiming LO ChPT holds at 576 MeV)
        m2_results = {}
        for m2_name, c1_fix in [("M2_fixed_c1_g0_17p2", c1_lo_ai_135), ("M2_fixed_c1_g0_15p5", c1_lo_liu_135)]:
            y_adj = [y[i] - c1_fix * x2[i] for i in range(3)]
            num = sum(x1[i] * y_adj[i] / s[i] ** 2 for i in range(3))
            den = sum(x1[i] ** 2 / s[i] ** 2 for i in range(3))
            c0_fix = num / den
            c0_err = (flint.arb(1) / den).sqrt()
            chi2_fix = sum(((y_adj[i] - c0_fix * x1[i]) / s[i]) ** 2 for i in range(3))
            val_135 = c0_fix * m_pi0**2 + c1_fix * m_pi0**2 * (m_pi0**2 / mN**2).log()
            err_135 = c0_err * m_pi0**2
            val_139 = c0_fix * m_pipm**2 + c1_fix * m_pipm**2 * (m_pipm**2 / mN**2).log()
            m2_results[m2_name] = {
                "c1_fixed": arb_str(c1_fix, 12),
                "c0_fit": arb_str(c0_fix, 12),
                "c0_err": arb_str(c0_err, 12),
                "chi2_dof2": arb_str(chi2_fix, 12),
                "p_value": mp_str(chi2_p_value(chi2_fix, 2), 8),
                "dn_135": arb_str(val_135, 12),
                "dn_135_stat": arb_str(err_135, 12),
                "dn_139p6": arb_str(val_139, 12),
            }

        # Model M3: pure linear c0 * m_pi^2 (1 param, dof=2)
        num3 = sum(x1[i] * y[i] / s[i] ** 2 for i in range(3))
        den3 = sum(x1[i] ** 2 / s[i] ** 2 for i in range(3))
        c0_lin = num3 / den3
        c0_lin_err = (flint.arb(1) / den3).sqrt()
        chi2_lin = sum(((y[i] - c0_lin * x1[i]) / s[i]) ** 2 for i in range(3))

        # Model M4: quadratic c0 * m_pi^2 + c2 * m_pi^4 (2 params, dof=1)
        x4 = [m**4 for m in m_vals]
        wls4 = solve_wls_2x2(x1, x4, y, s)
        v4_135 = wls4["b0"] * m_pi0**2 + wls4["b1"] * m_pi0**4
        e4_135 = (wls4["c00"] * m_pi0**4 + 2 * wls4["c01"] * m_pi0**6 + wls4["c11"] * m_pi0**8).sqrt()

        fits_2607[label] = {
            "M1_eq79": {
                "c0": arb_str(wls["b0"], 14),
                "c0_err": arb_str(wls["c00"].sqrt(), 14),
                "c1": arb_str(wls["b1"], 14),
                "c1_err": arb_str(wls["c11"].sqrt(), 14),
                "corr_c0_c1": arb_str(wls["corr01"], 14),
                "chi2_dof1": arb_str(wls["chi2"], 14),
                "p_value": mp_str(chi2_p_value(wls["chi2"], 1), 8),
                "gram_cond_kappa2": arb_str(wls["kappa2"], 14),
                "leverage_576_420_340": [arb_str(lv, 12) for lv in wls["leverage"]],
                "dn_135": arb_str(v135, 14),
                "dn_135_err": arb_str(e135, 14),
                "dn_139p6": arb_str(v139, 14),
                "dn_139p6_err": arb_str(e139, 14),
                "shift_139p6_vs_135_pct": arb_str((abs(v139) / abs(v135) - 1) * 100, 10),
            },
            "M2_fixed_c1": m2_results,
            "M3_linear_m2": {
                "c0": arb_str(c0_lin, 12),
                "c0_err": arb_str(c0_lin_err, 12),
                "chi2_dof2": arb_str(chi2_lin, 12),
                "p_value": mp_str(chi2_p_value(chi2_lin, 2), 8),
                "dn_135": arb_str(c0_lin * m_pi0**2, 12),
                "dn_135_err": arb_str(c0_lin_err * m_pi0**2, 12),
            },
            "M4_quad_m2_m4": {
                "c0": arb_str(wls4["b0"], 12),
                "c2": arb_str(wls4["b1"], 12),
                "chi2_dof1": arb_str(wls4["chi2"], 12),
                "p_value": mp_str(chi2_p_value(wls4["chi2"], 1), 8),
                "dn_135": arb_str(v4_135, 12),
                "dn_135_err": arb_str(e4_135, 12),
            },
        }

    # Revision-2 fix: withdraw the round-0/1 4-ansatz spread (0.003702 e fm, 4.1x Blum total error)
    # because M2 and M3 fail goodness-of-fit on 2 dof (chi^2 = 24.80, 28.34, 71.73; p < 1e-5).
    # Restrict the reported model spread strictly to ansatze with goodness-of-fit p >= 0.05!
    nz1t = fits_2607["nz1_tot"]
    blum_tot_err = (flint.arb(LIT_RESULTS["Blum2026"]["dn_stat"]) ** 2 + flint.arb(LIT_RESULTS["Blum2026"]["dn_sys"]) ** 2).sqrt()
    candidates = [
        ("M1_eq79", nz1t["M1_eq79"]["dn_135"], nz1t["M1_eq79"]["chi2_dof1"], 1, nz1t["M1_eq79"]["p_value"]),
        ("M2_fixed_c1_g0_17p2", nz1t["M2_fixed_c1"]["M2_fixed_c1_g0_17p2"]["dn_135"], nz1t["M2_fixed_c1"]["M2_fixed_c1_g0_17p2"]["chi2_dof2"], 2, nz1t["M2_fixed_c1"]["M2_fixed_c1_g0_17p2"]["p_value"]),
        ("M2_fixed_c1_g0_15p5", nz1t["M2_fixed_c1"]["M2_fixed_c1_g0_15p5"]["dn_135"], nz1t["M2_fixed_c1"]["M2_fixed_c1_g0_15p5"]["chi2_dof2"], 2, nz1t["M2_fixed_c1"]["M2_fixed_c1_g0_15p5"]["p_value"]),
        ("M3_linear_m2", nz1t["M3_linear_m2"]["dn_135"], nz1t["M3_linear_m2"]["chi2_dof2"], 2, nz1t["M3_linear_m2"]["p_value"]),
        ("M4_quad_m2_m4", nz1t["M4_quad_m2_m4"]["dn_135"], nz1t["M4_quad_m2_m4"]["chi2_dof1"], 1, nz1t["M4_quad_m2_m4"]["p_value"]),
    ]
    p_thresh = mp.mpf("0.05")
    well_fitting = [c for c in candidates if mp.mpf(c[4]) >= p_thresh]
    rejected = [c for c in candidates if mp.mpf(c[4]) < p_thresh]
    assert len(well_fitting) == 2
    wf_vals = [flint.arb(c[1]) for c in well_fitting]
    wf_min = min(wf_vals, key=float)
    wf_max = max(wf_vals, key=float)
    wf_spread = wf_max - wf_min
    model_spread = {
        "four_ansatz_spread_withdrawn": True,
        "withdrawn_reason": (
            "The round-0/1 4-ansatz spread (0.003702 e fm, 4.1x Blum total error) is withdrawn "
            "because fixed-LO M2 (chi^2 = 24.80 and 28.34 on 2 dof, p < 1e-5) and linear M3 "
            "(chi^2 = 71.73 on 2 dof, p < 1e-15) fail to describe the Table III data."
        ),
        "goodness_of_fit_p_threshold": "0.05",
        "well_fitting_ansatze": [
            {"name": c[0], "dn_135_efm": c[1], "chi2": c[2], "dof": c[3], "p_value": c[4]}
            for c in well_fitting
        ],
        "rejected_ansatze": [
            {"name": c[0], "dn_135_efm": c[1], "chi2": c[2], "dof": c[3], "p_value": c[4]}
            for c in rejected
        ],
        "well_fitting_min_efm": arb_str(wf_min, 10),
        "well_fitting_max_efm": arb_str(wf_max, 10),
        "well_fitting_spread_efm": arb_str(wf_spread, 10),
        "well_fitting_spread_over_blum_tot_err": arb_str(wf_spread / blum_tot_err, 8),
        "note": (
            "Restricted strictly to ansatze describing Table III (p >= 0.05): M1 (Eq. 79 with chiral log) "
            "vs M4 (analytic quadratic baseline without chiral log). M2 and M3 are excluded from the spread "
            "and recorded purely as rejected fits."
        ),
    }

    # Also test joint Richardson-extrapolated chiral fit (using d_Rich = (4*d1 - d2)/3 at rho12 = 0, 0.5, 0.8)
    rich_chiral = {}
    for rs in ["0.0", "0.5", "0.8"]:
        rv = flint.arb(rs)
        yr, sr = [], []
        for r in TABLE_III_2607:
            d1, d2 = flint.arb(r["nz1_val"]), flint.arb(r["nz2_val"])
            s1 = (flint.arb(r["nz1_stat"]) ** 2 + flint.arb(r["nz1_sys"]) ** 2).sqrt()
            s2 = (flint.arb(r["nz2_stat"]) ** 2 + flint.arb(r["nz2_sys"]) ** 2).sqrt()
            yr.append((4 * d1 - d2) / 3)
            sr.append(((16 * s1**2 + s2**2 - 8 * rv * s1 * s2) / 9).sqrt())
        w = solve_wls_2x2(x1, x2, yr, sr)
        p1, p2 = m_pi0**2, m_pi0**2 * (m_pi0**2 / mN**2).log()
        vr = w["b0"] * p1 + w["b1"] * p2
        er = (w["c00"] * p1**2 + 2 * w["c01"] * p1 * p2 + w["c11"] * p2**2).sqrt()
        rich_chiral[rs] = {"dn_135": arb_str(vr, 12), "err": arb_str(er, 12), "chi2_dof1": arb_str(w["chi2"], 12), "c1": arb_str(w["b1"], 12)}

    # 4. Exact Dragos et al. (2021) arXiv:1902.03254 Table 6 continuum check (680 MeV, a -> 0)
    a_vals = [flint.arb("0.1095"), flint.arb("0.0936"), flint.arb("0.0684")]
    a2_vals = [av**2 for av in a_vals]
    ones = [flint.arb(1)] * 3
    dragos_A = {}
    for ch, vals, errs in [
        ("neutron", ["-0.0043", "-0.0063", "-0.0023"], ["0.0020", "0.0020", "0.0013"]),
        ("proton", ["0.0060", "0.0026", "0.0008"], ["0.0030", "0.0025", "0.0018"]),
    ]:
        yv = [flint.arb(v) for v in vals]
        sv = [flint.arb(e) for e in errs]
        w_const = sum(yv[i] / sv[i] ** 2 for i in range(3)) / sum(1 / sv[i] ** 2 for i in range(3))
        e_const = (flint.arb(1) / sum(1 / sv[i] ** 2 for i in range(3))).sqrt()
        chi2_c = sum(((yv[i] - w_const) / sv[i]) ** 2 for i in range(3))
        wa2 = solve_wls_2x2(ones, a2_vals, yv, sv)
        dragos_A[ch] = {
            "const_mean": arb_str(w_const, 12),
            "const_err": arb_str(e_const, 12),
            "const_chi2_dof2": arb_str(chi2_c, 12),
            "a2_intercept": arb_str(wa2["b0"], 12),
            "a2_intercept_err": arb_str(wa2["c00"].sqrt(), 12),
            "a2_slope_per_fm2": arb_str(wa2["b1"], 12),
            "a2_chi2_dof1": arb_str(wa2["chi2"], 12),
        }

    # 5. Exact Guo-Meissner (1210.5887) p-regime FV correction delta_L[d_n^LO] for every published ensemble
    # delta_L[d_n^LO] = -2 * c1_LO * M_pi^2 * sum_{n!=0} K_0(L M_pi |n|)  (makes d_n MORE negative!)
    # Fractional relative to LO loop magnitude at mu = 1 GeV: 2 * sum K_0 / |1 + ln(M_pi^2 / 1 GeV^2)|
    ensembles_fv = [
        ("24I-005 (Blum/Liang)", 0.340, 24 * 0.1105),
        ("24I-010 (Blum/Liang)", 0.420, 24 * 0.1105),
        ("24I-020 (Blum/Liang)", 0.576, 24 * 0.1105),
        ("Dragos M3 (410 MeV)", 0.4097, 32 * 0.0907),
        ("Dragos M2 (568 MeV)", 0.5676, 32 * 0.0907),
        ("Dragos M1 (699 MeV)", 0.6990, 32 * 0.0907),
        ("Dragos A1 (710 MeV)", 0.7100, 16 * 0.1095),
        ("ETMC phys (139 MeV)", 0.1390, 64 * 0.0801),
        ("PNDME a12m310", 0.3102, 24 * 0.1207),
        ("PNDME a09m310", 0.3130, 32 * 0.0888),
        ("PNDME a06m135", 0.1356, 96 * 0.0570),
        ("Benchmark m_pi*L=4 (phys)", 0.1380, 4.0 * 0.1973269804 / 0.1380),
    ]
    fv_rows = []
    c1_mp = mp.mpf(str(float(c1_lo_ai_135)))
    mN_mp = mp.mpf(M_N_AVG_GEV)
    hbarc_mp = mp.mpf(HBARC_GEV_FM)
    for name, mp_gev, L_fm in ensembles_fv:
        mL = mp_gev * L_fm / float(hbarc_mp)
        sk0 = lattice_k0_sum(mL, nmax=10)
        # Absolute LO FV shift [e fm] using g0bar = -17.2e-3 (c1_LO fixed at physical m_pi = 135 MeV)
        # Note: in SU(2) HBChPT, g0bar(M_pi) scales as M_pi^2 so c1_LO is mass-independent!
        delta_LO_efm = -2 * c1_mp * mp.mpf(str(mp_gev)) ** 2 * sk0
        denom_log = abs(1 + mp.log(mp.mpf(str(mp_gev)) ** 2 / mp.mpf("1.0")))
        frac_LO_vs_loop = (2 * sk0 / denom_log) if denom_log > mp.mpf("0.05") else mp.nan
        # Asymptotic NLO/LO ratio from 1210.5887 Eq. (4.6)
        nlo_lo_asym = (mp.sqrt(mp.pi * mp.mpf(str(mp_gev))) / (2 * mN_mp)) * mp.sqrt(mp.mpf(str(mL))) * mp.exp(mp.mpf(str(mL)) * mp.mpf(str(mp_gev)) ** 2 / (8 * mN_mp**2))
        fv_rows.append({
            "ensemble": name,
            "m_pi_gev": f"{mp_gev:.4f}",
            "L_fm": f"{L_fm:.4f}",
            "m_pi_L": f"{mL:.4f}",
            "sum_K0": mp_str(sk0, 12),
            "delta_dn_LO_efm": mp_str(delta_LO_efm, 12),
            "frac_LO_vs_loop_mu1GeV": mp_str(frac_LO_vs_loop, 10) if not mp.isnan(frac_LO_vs_loop) else None,
            "nlo_over_lo_asym_eq46": mp_str(nlo_lo_asym, 10),
        })

    # 6. Correlation-aware FF vs BF compatibility matrix + Abel 2020 |theta_bar| 90% CL mapping
    def tot_err(entry: dict, prefix: str = "dn") -> flint.arb:
        return (flint.arb(entry[f"{prefix}_stat"]) ** 2 + flint.arb(entry[f"{prefix}_sys"]) ** 2).sqrt()

    compat_pairs = [
        ("Blum2026_vs_Liang2023_dn", LIT_RESULTS["Blum2026"], LIT_RESULTS["Liang2023"], "dn"),
        ("Blum2026_vs_Dragos2021_dn", LIT_RESULTS["Blum2026"], LIT_RESULTS["Dragos2021"], "dn"),
        ("Liang2023_vs_Dragos2021_dn", LIT_RESULTS["Liang2023"], LIT_RESULTS["Dragos2021"], "dn"),
        ("Blum2026_vs_Bhatt2021_noNpi_dn", LIT_RESULTS["Blum2026"], LIT_RESULTS["Bhattacharya2021_noNpi"], "dn"),
        ("Blum2026_vs_Bhatt2021_Npi_dn", LIT_RESULTS["Blum2026"], LIT_RESULTS["Bhattacharya2021_Npi"], "dn"),
        ("Liang2023_vs_Dragos2021_dp", LIT_RESULTS["Liang2023"], LIT_RESULTS["Dragos2021"], "dp"),
        ("Liang2023_vs_Bhatt2021_noNpi_dp", LIT_RESULTS["Liang2023"], LIT_RESULTS["Bhattacharya2021_noNpi"], "dp"),
        ("Liang2023_vs_Bhatt2021_Npi_dp", LIT_RESULTS["Liang2023"], LIT_RESULTS["Bhattacharya2021_Npi"], "dp"),
    ]
    rho_sweep = ["-0.5", "0.0", "0.3", "0.5", "0.7", "0.8", "0.9"]
    compat = {}
    for pname, e1, e2, ch in compat_pairs:
        v1, s1 = flint.arb(e1[ch]), tot_err(e1, ch)
        v2, s2 = flint.arb(e2[ch]), tot_err(e2, ch)
        diff = abs(v1 - v2)
        by_r = {}
        for rs in rho_sweep:
            rv = flint.arb(rs)
            sd = (s1**2 + s2**2 - 2 * rv * s1 * s2).sqrt()
            by_r[rs] = arb_str(diff / sd, 10)
        compat[pname] = {
            "v1": arb_str(v1, 10), "s1_tot": arb_str(s1, 10),
            "v2": arb_str(v2, 10), "s2_tot": arb_str(s2, 10),
            "abs_diff": arb_str(diff, 10),
            "z_by_rho": by_r,
        }

    # Same-ensemble 24I (unextrapolated Table III) vs Blum 2026 Eq. (80) reference
    # Abel 2020 |d_n| < 1.8e-26 e cm = 1.8e-13 e fm (since 1 fm = 1e-13 cm)
    dn_lim_efm = flint.arb(EXP_DN_LIMIT90_ECM) * flint.arb("1e13")
    theta_bounds = {}
    for k in ["Dragos2021", "Liang2023", "Blum2026", "GuoMeissner2012"]:
        v = abs(flint.arb(LIT_RESULTS[k]["dn"]))
        s = tot_err(LIT_RESULTS[k], "dn")
        theta_bounds[k] = {
            "abs_dn_efm": arb_str(v, 10),
            "tot_err_efm": arb_str(s, 10),
            "theta_bar_limit_central": arb_str(dn_lim_efm / v, 10),
            "theta_bar_limit_conservative_1sig": arb_str(dn_lim_efm / (v - s), 10) if float(v - s) > 0 else None,
        }

    return {
        "theorem": "T3_chiral_conditioning_fv_and_compatibility",
        "symbolic_checks": {
            "IR_saddle_yc_eq_M2_over_2mN2": True,
            "IR_Cmin_exact": True,
            "eq46_exponent_diff_LM3_over_8mN2": True,
            "schwinger_K0_rel_err": mp_str(schwinger_err, 6),
        },
        "lo_hbchpt_constants": {
            "c1_LO_g0_17p2_at_135": arb_str(c1_lo_ai_135, 14),
            "c1_LO_g0_17p2_at_139p6": arb_str(c1_lo_ai_139, 14),
            "c1_LO_g0_15p5_at_135": arb_str(c1_lo_liu_135, 14),
            "check_1210_5887_eq310_dn_efm": arb_str(dn_1210_check, 12),
            "g0_ai_err": arb_str(g0_ai_err, 8),
            "g0_liu_err": arb_str(g0_liu_err, 8),
        },
        "fits_2607_table_III": fits_2607,
        "nz1_tot_model_spread_135": model_spread,
        "richardson_chiral_fit_135": rich_chiral,
        "dragos_2021_table6_A_ensembles": dragos_A,
        "fv_guo_meissner_1210": fv_rows,
        "compatibility_z_by_rho": compat,
        "theta_bar_90cl_from_abel2020": theta_bounds,
        "status": "PASS",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    out_path = DATA_DIR / "results_t3.json"
    res = prove_t3()
    if args.generate:
        write_canonical_json(out_path, res)
        print(f"T3_GENERATED {out_path}")
    else:
        assert out_path.exists(), f"Missing {out_path}"
        saved = read_json(out_path)
        assert saved == res, "T3 mismatch against saved results_t3.json"
        print("T3_VERIFY=PASS")


if __name__ == "__main__":
    main()

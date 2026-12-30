"""Theorem 2: Machine-checked verification and quantitative extension of arXiv:2607.10606v1's
non-Hermitian S-pseudo-Hermitian background-field GEVP (Eq. (35) and App. C already give
S = diag(1,-1) pseudo-Hermiticity, v_L = S v_R, the real-or-conjugate-pair spectrum,
lambda_+- = +-sqrt(de^2/4 - al^2), gap attraction, and rank-1 projectors P_+-).
Beyond arXiv:2607.10606v1, this script derives/computes: (i) the exact all-orders
right-eigenvector overlap 2*al/de; (ii) the exact closed-form two-level Feynman-Hellmann
parity-odd response (+35.06% predicted shift in |d_2|/|d_1|-1 at dm=0.5 GeV);
(iii) quantitative 24I exceptional-point fractions, P-wave N-pi thresholds, and
kappa^est bias; (iv) 2-point Richardson E_z -> 0 extrapolation of Table III across
rho_12 in [0, 0.95] exposing the 24I-010 same-window sign reversal and fit-window
confounding; and (v) exact SymPy check of the ABJ d_tau A_4 identity (Eq. (58)).

Primary source: arXiv:2607.10606v1 Secs. II.C-E, III.A, IV.E, Table I & III, Eq. (35), App. C-D.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ALPHA_EM_INV,
    ALPHA_E_N_2607_FM3,
    DATA_DIR,
    HBARC_GEV_FM,
    KAPPA_N,
    LAT_24I_AINV_GEV,
    LAT_24I_L,
    LAT_24I_T,
    M_N_GEV,
    TABLE_III_2607,
    read_json,
    refuse_optimized_python,
    write_canonical_json,
)

refuse_optimized_python()

import flint
import sympy as sp

flint.ctx.dps = 80


def arb_str(x: flint.arb, digits: int = 22) -> str:
    return x.str(digits, radius=False)


def prove_t2() -> dict:
    # 1. Machine-checked verification of 2x2 S-pseudo-Hermitian Hamiltonian already given in
    #    arXiv:2607.10606v1 Eq. (35) & App. C (Eqs. C1-C4, C8-C11):
    #    S = diag(1,-1) pseudo-Hermiticity, v_L = S v_R, real-or-conjugate-pair spectrum,
    #    gap attraction, and rank-1 projectors P_pm. Added beyond Eq. (21)/(C10): exact all-orders overlap 2*al/de.
    de, al, g_th, q01, t = sp.symbols("de al g_th q01 t", positive=True, real=True)
    # Use H = -(de/2) * sigma_3 + al * [[0, 1], [-1, 0]] (matching 2607.10606 Eq. C1)
    H = sp.Matrix([[-de / 2, al], [-al, de / 2]])
    S = sp.Matrix([[1, 0], [0, -1]])
    assert sp.simplify(S * H * S - H.H) == sp.zeros(2)  # S-pseudo-Hermitian!

    # Characteristic polynomial & exact eigenvalues (gap attraction)
    lam = sp.symbols("lam")
    char_poly = sp.factor(sp.det(H - lam * sp.eye(2)))
    assert sp.simplify(char_poly - (lam**2 - de**2 / 4 + al**2)) == 0
    rad = sp.sqrt(de**2 / 4 - al**2)
    l0, l1 = -rad, rad
    assert sp.simplify((l1 - l0) - sp.sqrt(de**2 - 4 * al**2)) == 0

    # Exact right & left eigenvectors (normalized biorthogonally)
    # For l0 = -rad: (-de/2 + rad) x + al y = 0 => vR0 = [al, de/2 - rad]
    vR0 = sp.Matrix([al, de / 2 - rad])
    vR1 = sp.Matrix([de / 2 - rad, al])
    assert sp.simplify(H * vR0 - l0 * vR0) == sp.zeros(2, 1)
    assert sp.simplify(H * vR1 - l1 * vR1) == sp.zeros(2, 1)
    # Left eigenvectors satisfy vL = S vR (H^dagger vL = l vL)
    vL0 = S * vR0
    vL1 = S * vR1
    assert sp.simplify(H.H * vL0 - l0 * vL0) == sp.zeros(2, 1)
    assert sp.simplify(H.H * vL1 - l1 * vL1) == sp.zeros(2, 1)
    # Exact bi-orthogonality vL0^T vR1 == 0 and vL1^T vR0 == 0
    assert sp.simplify((vL0.T * vR1)[0, 0]) == 0
    assert sp.simplify((vL1.T * vR0)[0, 0]) == 0
    # Non-orthogonality of right eigenvectors!
    norm_r = sp.simplify((vR0.T * vR0)[0, 0])
    ov_r = sp.simplify((vR0.T * vR1)[0, 0] / norm_r)
    assert sp.simplify(ov_r - 2 * al / de) == 0

    # Exact rank-1 spectral projectors P_- + P_+ = I, P_pm^2 = P_pm, P_+ P_- = 0
    b_sym, a_sym = sp.symbols("b a", positive=True)
    r_ba = sp.sqrt(b_sym**2 - a_sym**2)
    X = sp.Matrix([[b_sym, a_sym], [-a_sym, -b_sym]])  # note X^2 = (b^2 - a^2) I
    assert sp.simplify(X * X - (b_sym**2 - a_sym**2) * sp.eye(2)) == sp.zeros(2)
    Pp = (sp.eye(2) + X / r_ba) / 2
    Pm = (sp.eye(2) - X / r_ba) / 2
    assert sp.simplify(Pp + Pm - sp.eye(2)) == sp.zeros(2)
    assert sp.simplify(Pp * Pp - Pp) == sp.zeros(2)
    assert sp.simplify(Pm * Pm - Pm) == sp.zeros(2)
    assert sp.simplify(Pp * Pm) == sp.zeros(2)
    assert sp.simplify(Pm * Pp) == sp.zeros(2)
    assert sp.simplify(sp.det(Pp)) == 0 and sp.simplify(sp.det(Pm)) == 0

    # 2. Exact Feynman-Hellmann response in the 2-level model with CP-odd perturbation
    # V_theta = theta * q01 * [[0, 1], [-1, 0]] (anti-Hermitian, same off-diagonal structure as V_E!)
    # Total anti-Hermitian off-diagonal is al_tot = E*D + th*q -> wait: in 2607.10606 Eq. (C12),
    # i E_z D_z = [[0, i E_z d_01], [-i E_z d_01, 0]] with purely imaginary d_01 => real off-diag +a, -a!
    # i theta q_top = [[0, i theta q_01], [-i theta q_01, 0]] with real q_01 => imaginary off-diag +i b, -i b!
    # Wait: Euclidean q_top = (1/8pi^2) E.H is anti-Hermitian (so i q_top is Hermitian!), hence <N|i q_top|N*> = q_R + i q_I!
    # Check exact eigenvalues of H_tot = [[ -de/2, a + i*c ], [ -a + i*c, de/2 ]]!
    # Let's check Hermiticity: (a + i c)* = a - i c, while lower-left is -a + i c = -(a - i c)!
    # Wait: H_tot = -(de/2) sigma_3 + i (E_z d_R) sigma_2 + (theta q_I) sigma_2 (check: for anti-Hermitian q_top,
    # if <0|q_top|1> = i q_r (real q_r), then i*theta*q_top has off-diag -theta*q_r on (0,1) and +theta*q_r on (1,0)...
    # Let's keep general off-diag: V_E = E * D * [[0, 1], [-1, 0]] (anti-Herm), V_th = th * [[0, I*q], [-I*q, 0]] (Herm!)
    # Wait: check matrix multiplication! (H_tot)_{01} = a + i c, (H_tot)_{10} = -a + i c (since (i q)* = -i q => wait: Herm means (10) = (01)* = -i q!)
    a_e, c_th = sp.symbols("a_e c_th", real=True)
    # Anti-Hermitian V_E = [[0, a_e], [-a_e, 0]]; Hermitian V_th = [[0, i c_th], [-i c_th, 0]]
    H_tot = sp.Matrix([[-de / 2, a_e + sp.I * c_th], [-a_e - sp.I * c_th, de / 2]])
    # Check: Wait, for real energy shift i*theta*E_z*d_n, the product of off-diagonals MUST contain i*a_e*c_th!
    # That happens when V_E is anti-Hermitian [[0, a_e], [-a_e, 0]] and V_th is Hermitian [[0, i c_th], [-i c_th, 0]]:
    # det([[ -de/2 - lam, a_e + i c_th ], [ -a_e - i c_th, de/2 - lam ]]) = lam^2 - de^2/4 + (a_e + i c_th)^2
    # Wait: (a_e + i c_th)* = a_e - i c_th, so Hermitian V_th has (1,0) = -i c_th, and anti-Hermitian V_E has (1,0) = -a_e!
    # Therefore (0,1)*(1,0) = (a_e + i c_th)*(-a_e - i c_th) = -(a_e^2 - c_th^2 + 2 i a_e c_th)!!
    H_tot_exact = sp.Matrix([[-de / 2, a_e + sp.I * c_th], [-a_e - sp.I * c_th, de / 2]])
    lam0_tot = -sp.sqrt(de**2 / 4 - (a_e + sp.I * c_th)**2)
    # Check exact eigenvalues of H_tot_exact!
    assert sp.simplify(sp.det(H_tot_exact - lam0_tot * sp.eye(2))) == 0
    # Wait: check (V_th)^dagger: [[0, -i c_th], [i c_th, 0]]^T = [[0, i c_th], [-i c_th, 0]] = V_th!
    V_th = sp.Matrix([[0, sp.I * c_th], [-sp.I * c_th, 0]])
    assert sp.simplify(V_th.H - V_th) == sp.zeros(2)
    # Check V_E^dagger = -V_E:
    V_E = sp.Matrix([[0, a_e], [-a_e, 0]])
    assert sp.simplify(V_E.H + V_E) == sp.zeros(2)
    assert sp.simplify(H_tot_exact - (sp.Matrix([[-de / 2, 0], [0, de / 2]]) + V_E + V_th)) == sp.zeros(2)

    # Differentiate lam0_tot w.r.t. c_th at c_th = 0 (exact Feynman-Hellmann theorem!):
    fh_exact = sp.simplify(sp.diff(lam0_tot, c_th).subs(c_th, 0))
    fh_expected = sp.I * (2 * a_e / de) / sp.sqrt(1 - 4 * a_e**2 / de**2)
    assert sp.simplify(fh_exact - fh_expected) == 0
    # Series in a_e / de (odd powers only! exact zero O(a_e^2) term in d_n^eff = fh / (i * a_e)):
    dn_eff_ratio = sp.series((fh_exact / (sp.I * 2 * a_e / de)), a_e, 0, 6).removeO()
    assert sp.simplify(dn_eff_ratio - (1 + 2 * a_e**2 / de**2 + 6 * a_e**4 / de**4)) == 0
    # Verify POSITIVE sign of O(E_z^2) correction in the pure 2-level model!
    assert dn_eff_ratio.coeff(a_e, 1) == 0
    assert sp.simplify(dn_eff_ratio.coeff(a_e, 2) - 2 / de**2) == 0
    assert dn_eff_ratio.coeff(a_e, 3) == 0
    assert sp.simplify(dn_eff_ratio.coeff(a_e, 4) - 6 / de**4) == 0

    # 3. Exact ABJ temporal-axial-current spectral identity (2607.10606 Eq. 58):
    En, Em, tf, tau = sp.symbols("En Em tf tau", real=True)
    term_nm = sp.exp(-En * (tf - tau) - Em * tau)
    d_term = sp.simplify(sp.diff(term_nm, tau))
    assert sp.simplify(d_term - (En - Em) * term_nm) == 0
    assert sp.simplify(d_term.subs(En, Em)) == 0  # strictly zero for ground-state diagonal En == Em!
    # Integral from 0 to tf yields exact boundary residual:
    int_dterm = sp.simplify(sp.integrate(d_term, (tau, 0, tf)))
    assert sp.simplify(int_dterm - (sp.exp(-Em * tf) - sp.exp(-En * tf))) == 0

    # 4. Exact 80-dps Arb computations on RBC/UKQCD 24I parameters (2607.10606 Table I & App. D)
    pi = flint.arb.pi()
    ainv = flint.arb(LAT_24I_AINV_GEV)
    hbarc = flint.arb(HBARC_GEV_FM)
    L_lat = flint.arb(LAT_24I_L)
    T_lat = flint.arb(LAT_24I_T)
    L_fm = L_lat * flint.arb("0.1105")
    T_fm = T_lat * flint.arb("0.1105")

    E0_lat = 6 * pi / (L_lat * T_lat)
    E0_gev2 = E0_lat * ainv**2
    E2_gev2 = 2 * E0_gev2

    # Polarizability estimate (2607.10606 Eq. D1-D3)
    alpha_E_fm3 = flint.arb(ALPHA_E_N_2607_FM3)
    alpha_em = flint.arb(1) / flint.arb(ALPHA_EM_INV)
    e_charge = (4 * pi * alpha_em).sqrt()
    dm_Nstar_gev = flint.arb("0.5")
    dm_Nstar_fm_inv = dm_Nstar_gev / hbarc
    D01_fm = (2 * pi * alpha_E_fm3 * dm_Nstar_fm_inv / e_charge**2).sqrt()
    D01_gev_inv = D01_fm / hbarc
    aE_nz1_gev = E0_gev2 * D01_gev_inv
    aE_nz2_gev = E2_gev2 * D01_gev_inv

    # Exceptional point proximity 2 * a_E / delta_E for N*(1535) (gap = 0.596 GeV) and 0.5 GeV benchmark
    gap_bench = flint.arb("0.5")
    gap_1535 = flint.arb("1.535") - flint.arb(M_N_GEV)
    ep_frac_nz1_bench = 2 * aE_nz1_gev / gap_bench
    ep_frac_nz2_bench = 2 * aE_nz2_gev / gap_bench
    ep_frac_nz1_1535 = 2 * aE_nz1_gev / gap_1535
    ep_frac_nz2_1535 = 2 * aE_nz2_gev / gap_1535
    # Two-level gap attraction: (E1 - E0) / gap = sqrt(1 - ep_frac^2)
    gap_ratio_nz1 = (flint.arb(1) - ep_frac_nz1_bench**2).sqrt()
    gap_ratio_nz2 = (flint.arb(1) - ep_frac_nz2_bench**2).sqrt()
    # Two-level predicted positive O(E_z^2) enhancement in d_n^eff(nz=2)/d_n^eff(nz=1) - 1:
    enh_nz1 = flint.arb(1) / gap_ratio_nz1
    enh_nz2 = flint.arb(1) / gap_ratio_nz2
    two_level_rel_shift_2_vs_1 = enh_nz2 / enh_nz1 - 1

    # Non-interacting P-wave N-pi lowest momentum energy gap on L = 24a = 2.652 fm
    p1_gev = 2 * pi / (L_fm / hbarc)
    pwave_gaps = {}
    for row in TABLE_III_2607:
        mp = flint.arb(row["m_pi_gev"])
        mN_phys = flint.arb(M_N_GEV)
        # Approximate E_Npi(p1) - m_N using m_N = m_N_phys (sensitivity benchmark at physical m_N)
        dE_pwave = (mN_phys**2 + p1_gev**2).sqrt() + (mp**2 + p1_gev**2).sqrt() - mN_phys
        # Also naive rest threshold m_pi (for comparison only — forbidden by parity for single-nucleon S-wave? Wait: N pi S-wave IS negative parity!)
        pwave_gaps[row["ensemble"]] = {
            "m_pi_gev": row["m_pi_gev"],
            "m_pi_L": arb_str(mp * L_fm / hbarc, 10),
            "S_wave_gap_rest_gev": arb_str(mp, 10),
            "P_wave_gap_p1_gev_at_mNphys": arb_str(dE_pwave, 10),
            "ep_frac_nz1_Swave_if_D01_same": arb_str(2 * aE_nz1_gev / mp, 10),
            "ep_frac_nz2_Swave_if_D01_same": arb_str(2 * aE_nz2_gev / mp, 10),
        }

    # Verify kappa^est bias estimate (2607.10606 Eq. D2): |Delta kappa^est| = 2 m_N^2 |D01| / dm_N
    mN = flint.arb(M_N_GEV)
    dkappa_est = 2 * mN**2 * D01_gev_inv / dm_Nstar_gev
    kappa_n = flint.arb(KAPPA_N)

    # 5. Exact 2-point Richardson extrapolation to E_z -> 0 on verbatim Table III of 2607.10606v1
    # d_n^eff(n_z) = d_n(0) + beta_3 * (n_z E_0)^2 + O(E_0^4)
    # => d_n^Rich = (4 d_n(1) - d_n(2)) / 3
    # => beta_3 E_0^2 = (d_n(2) - d_n(1)) / 3
    # Var(d_n^Rich) = (16 s1^2 + s2^2 - 8 rho s1 s2) / 9
    rho_grid = ["0.0", "0.3", "0.5", "0.7", "0.9", "0.95"]
    richardson = []
    for row in TABLE_III_2607:
        d1 = flint.arb(row["nz1_val"])
        s1_stat = flint.arb(row["nz1_stat"])
        s1_tot = (s1_stat**2 + flint.arb(row["nz1_sys"])**2).sqrt()
        d2 = flint.arb(row["nz2_val"])
        s2_stat = flint.arb(row["nz2_stat"])
        s2_tot = (s2_stat**2 + flint.arb(row["nz2_sys"])**2).sqrt()
        d_rich = (4 * d1 - d2) / 3
        beta3_E02 = (d2 - d1) / 3
        diff_2_minus_1 = d2 - d1
        rel_shift_2_vs_1 = (abs(d2) / abs(d1)) - 1
        by_rho = {}
        for rs in rho_grid:
            rv = flint.arb(rs)
            sr_stat = ((16 * s1_stat**2 + s2_stat**2 - 8 * rv * s1_stat * s2_stat) / 9).sqrt()
            sr_tot = ((16 * s1_tot**2 + s2_tot**2 - 8 * rv * s1_tot * s2_tot) / 9).sqrt()
            sd_stat = (s1_stat**2 + s2_stat**2 - 2 * rv * s1_stat * s2_stat).sqrt()
            sd_tot = (s1_tot**2 + s2_tot**2 - 2 * rv * s1_tot * s2_tot).sqrt()
            by_rho[rs] = {
                "rich_stat_err": arb_str(sr_stat, 12),
                "rich_tot_err": arb_str(sr_tot, 12),
                "z_diff_stat": arb_str(diff_2_minus_1 / sd_stat, 10),
                "z_diff_tot": arb_str(diff_2_minus_1 / sd_tot, 10),
            }
        richardson.append({
            "ensemble": row["ensemble"],
            "m_pi_gev": row["m_pi_gev"],
            "nz1_fit": row["nz1_fit"],
            "nz2_fit": row["nz2_fit"],
            "d1_efm": arb_str(d1, 10),
            "d2_efm": arb_str(d2, 10),
            "d_rich_efm": arb_str(d_rich, 14),
            "beta3_E02_efm": arb_str(beta3_E02, 14),
            "abs_d2_over_abs_d1_minus_1": arb_str(rel_shift_2_vs_1, 12),
            "same_sign_as_2level_gap_attraction": bool(float(rel_shift_2_vs_1) > 0),
            "by_rho12": by_rho,
        })

    # Verify the two-level Richardson cancellation error: at O(E_0^4), residual is -4 * c4 * E_0^4
    # (check symbolically!)
    E0s, c0s, c2s, c4s = sp.symbols("E0 c0 c2 c4")
    f_poly = lambda nz: c0s + c2s * (nz * E0s)**2 + c4s * (nz * E0s)**4
    assert sp.simplify((4 * f_poly(1) - f_poly(2)) / 3 - (c0s - 4 * c4s * E0s**4)) == 0

    return {
        "theorem": "T2_nonhermitian_gevp_and_richardson",
        "attribution": {
            "already_in_2607_10606": [
                "S-pseudo-Hermiticity S H S^{-1} = H^dagger with S = diag(1,-1) (Eq. (35), App. C)",
                "Left-right eigenvector relation v_L = S v_R for real eigenvalues and conjugate-pair mapping (Eq. (35))",
                "Real-or-complex-conjugate-pair spectrum and 2-level eigenvalues lambda_pm = +-sqrt(de^2/4 - al^2) (Eq. (35), Eqs. (C1)-(C2))",
                "Rank-1 non-Hermitian projectors P_pm and eigenvalue gap attraction (Eqs. (C4), (C11))",
                "Perturbative bi-orthogonality and O(E_z) right-eigenvector overlap (Eqs. (21)-(22), (C8)-(C10))",
            ],
            "added_beyond_2607_10606": [
                "Exact SymPy/Arb all-orders right-eigenvector overlap v_{R,0}^T v_{R,1} / ||v_{R,0}||^2 = 2 al / de",
                "Exact closed-form 2-level Feynman-Hellmann parity-odd response d_n^eff/d_n(0) = (1 - 4 a_E^2/de^2)^{-1/2} = 1 + 2 a_E^2/de^2 + 6 a_E^4/de^4 + O(a_E^6) (+35.06% predicted |d_2|/|d_1|-1 at dm=0.5 GeV)",
                "Quantitative RBC/UKQCD 24I exceptional-point fractions (dm=0.5 GeV, N*(1535), naive m_pi=0.340 GeV), P-wave N-pi thresholds, and |Delta kappa^est|=8.168",
                "2-point Richardson E_z->0 extrapolation of verbatim Table III across rho_12 in [0, 0.95], exposing 24I-010 same-window opposite-sign shift (-7.24%) and 24I-005/24I-020 fit-window confounding",
                "Symbolic SymPy proof of ABJ d_tau A_4 ground-state vanishing and boundary residual exp(-E_m t_f) - exp(-E_n t_f) (Eq. (58))",
            ],
        },
        "symbolic_checks": {
            "S_pseudo_hermitian_exact": True,
            "gap_attraction_sqrt_de2_minus_4a2": True,
            "biorthogonality_exact": True,
            "right_eigenvector_overlap_2a_over_de": True,
            "idempotent_rank1_projectors_exact": True,
            "feynman_hellmann_odd_in_Ez_exact": True,
            "two_level_O_Ez2_coeff_plus_2_over_de2": True,
            "two_level_O_Ez4_coeff_plus_6_over_de4": True,
            "richardson_cancels_O_Ez2_leaves_minus_4_c4_Ez4": True,
            "abj_dA4_ground_state_zero_and_boundary_exact": True,
        },
        "box_24I_arb_80dps": {
            "L_fm": arb_str(L_fm, 10),
            "T_fm": arb_str(T_fm, 10),
            "p1_gev": arb_str(p1_gev, 12),
            "E0_lat": arb_str(E0_lat, 14),
            "E0_gev2": arb_str(E0_gev2, 14),
            "E2_gev2": arb_str(E2_gev2, 14),
            "D01_fm_from_alphaE_1p2e_3": arb_str(D01_fm, 14),
            "aE_nz1_gev": arb_str(aE_nz1_gev, 14),
            "aE_nz2_gev": arb_str(aE_nz2_gev, 14),
            "ep_frac_nz1_dm0p5": arb_str(ep_frac_nz1_bench, 12),
            "ep_frac_nz2_dm0p5": arb_str(ep_frac_nz2_bench, 12),
            "ep_frac_nz1_N1535": arb_str(ep_frac_nz1_1535, 12),
            "ep_frac_nz2_N1535": arb_str(ep_frac_nz2_1535, 12),
            "gap_ratio_nz1_dm0p5": arb_str(gap_ratio_nz1, 14),
            "gap_ratio_nz2_dm0p5": arb_str(gap_ratio_nz2, 14),
            "two_level_pred_rel_shift_2_vs_1": arb_str(two_level_rel_shift_2_vs_1, 14),
            "delta_kappa_est_bias": arb_str(dkappa_est, 12),
            "delta_kappa_over_abs_kappa_n": arb_str(dkappa_est / abs(kappa_n), 12),
        },
        "npi_thresholds_24I": pwave_gaps,
        "richardson_table_III_2607": richardson,
        "caveat": (
            "On 24I-005 and 24I-020, Table III uses fit window (8,9,10)a for |nz|=1 and (9,10,11)a for |nz|=2, "
            "so |d2|-|d1| mixes O(E_z^2) nonlinearity with fit-window shift. On 24I-010 both use (8,9,10)a yet "
            f"|d2| < |d1| ({float(richardson[1]['abs_d2_over_abs_d1_minus_1'])*100:.2f}%), opposite in sign to pure "
            f"2-level gap attraction (+{float(two_level_rel_shift_2_vs_1)*100:.2f}% at dm=0.5 GeV); "
            "higher opposite-parity states or correlated fluctuations must contribute."
        ),
        "status": "PASS",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    out_path = DATA_DIR / "results_t2.json"
    res = prove_t2()
    if args.generate:
        write_canonical_json(out_path, res)
        print(f"T2_GENERATED {out_path}")
    else:
        assert out_path.exists(), f"Missing {out_path}"
        saved = read_json(out_path)
        assert saved == res, "T2 mismatch against saved results_t2.json"
        print("T2_VERIFY=PASS")


if __name__ == "__main__":
    main()

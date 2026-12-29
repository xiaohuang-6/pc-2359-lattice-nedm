"""Theorem 4: Exact topological-sampling variance scaling (single time-slice Feynman-Hellmann
vs global Q), correlated eta'-length SNR gain, RMS |Q| across published ensembles,
exact Gaussian/Hermite fixed-|Q| <= Q_max truncation bias, Markov N_eff under topological freezing,
b_2 non-Gaussianity, and O(theta_bar^3) Taylor-expansion truncation bound.

Primary sources: arXiv:2604.28035 Eq. (53), arXiv:2607.10606 Table I & II,
arXiv:2101.07230 Table I & Sec. IV, arXiv:2301.04331 Table I, arXiv:2011.01084.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DATA_DIR,
    HBARC_GEV_FM,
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


def prove_t4() -> dict:
    # 1. Symbolic proofs:
    # (a) Exact non-Gaussian topological cumulant expansion from free energy
    # F(theta) = (chi_t V / 2) theta^2 [ 1 + b2 theta^2 + b4 theta^4 + ... ]
    th, chi, V, b2, b4 = sp.symbols("th chi V b2 b4", positive=True)
    Z_log = -chi * V * th**2 / 2 * (1 + b2 * th**2 + b4 * th**4)
    # Wait: in Euclidean QCD, Z(theta)/Z(0) = <exp(-i theta Q)> = exp(-V f(theta))
    # with f(theta) = (chi/2) theta^2 (1 + b2 theta^2 + b4 theta^4 + ...)
    # Cumulants: kappa_2 = <Q^2> = - (d^2/dtheta^2) ln Z|_{0} = chi V
    # kappa_4 = <Q^4>_c = + (d^4/dtheta^4) ln Z|_{0} = -12 * chi * V * b2!
    # Check: exp(-chi V th^2/2 - chi V b2 th^4/2) vs 1 - th^2/2 <Q^2> + th^4/24 <Q^4>
    k2 = sp.simplify(-sp.diff(Z_log, th, 2).subs(th, 0))
    k4 = sp.simplify(sp.diff(Z_log, th, 4).subs(th, 0))
    k6 = sp.simplify(-sp.diff(Z_log, th, 6).subs(th, 0))
    assert sp.simplify(k2 - chi * V) == 0
    assert sp.simplify(k4 - (-12 * chi * V * b2)) == 0
    assert sp.simplify(k6 - (360 * chi * V * b4)) == 0
    # Excess kurtosis = kappa_4 / kappa_2^2 = -12 b2 / (chi V) -> vanishes as 1/V!
    assert sp.simplify(k4 / k2**2 + 12 * b2 / (chi * V)) == 0

    # (b) Exact linear-in-theta_bar relative bias from O(theta_bar^3) term in <O exp(-i theta Q)>/<exp(-i theta Q)>:
    # Numerator connected expansion: <O>_theta = <O> - i th <OQ>_c - (th^2/2)<OQ^2>_c + (i th^3/6)<OQ^3>_c + ...
    # If <OQ^3>_c / <OQ>_c ~ kappa_4 / kappa_2 = -12 b2 (for a CP-odd observable linear in local charge),
    # then relative O(theta^2) truncation error = |b2| * 2 * theta^2 (actually (-12 b2)/6 = -2 b2 theta^2)!
    rel_err_th = sp.simplify((k4 / (6 * k2)) * th**2)
    assert sp.simplify(rel_err_th + 2 * b2 * th**2) == 0

    # (c) Exact Gaussian truncation bias for |Q| <= Q_max:
    # For Z ~ N(0, 1) truncated to |Z| <= c:
    # E[Z^2 | |Z| <= c] = 1 - 2 c phi(c) / (2 Phi(c) - 1)
    # Exact symbolic derivative check: d/dc [erf(c/sqrt(2)) - sqrt(2/pi) c exp(-c^2/2)] = sqrt(2/pi) c^2 exp(-c^2/2)
    c_sym = sp.symbols("c", positive=True)
    num_t = sp.erf(c_sym / sp.sqrt(2)) - sp.sqrt(2 / sp.pi) * c_sym * sp.exp(-c_sym**2 / 2)
    assert sp.simplify(sp.diff(num_t, c_sym) - sp.sqrt(2 / sp.pi) * c_sym**2 * sp.exp(-c_sym**2 / 2)) == 0

    # (d) Exact correlated time-slice variance formula for q(t) with exponential autocorrelation exp(-|t|/xi):
    # Sum_{t, t'=0}^{T-1} exp(-|t-t'|/xi) = T * (1 + r)/(1 - r) - 2 r (1 - r^T)/(1 - r)^2, where r = exp(-1/xi)
    T_s, r_s = sp.symbols("T r", positive=True)
    S_geom = T_s * (1 + r_s) / (1 - r_s) - 2 * r_s * (1 - r_s**T_s) / (1 - r_s) ** 2
    # Check exact value at T = 4: 4 + 6r + 4r^2 + 2r^3
    explicit_4 = sum(r_s ** abs(i - j) for i in range(4) for j in range(4))
    assert sp.simplify(S_geom.subs(T_s, 4) - explicit_4) == 0

    # (e) Exact Markov-chain effective sample size (Sokal/Wolff):
    # N_eff = N / (2 * tau_int), where for AR(1) rho(k) = exp(-k/tau), tau_int = 1/2 + sum_{k>=1} rho(k) = (1+rho)/(2(1-rho))
    rho_s = sp.symbols("rho", positive=True)
    tau_int_ar1 = sp.Rational(1, 2) + rho_s / (1 - rho_s)
    assert sp.simplify(tau_int_ar1 - (1 + rho_s) / (2 * (1 - rho_s))) == 0

    # 2. 80-dps Arb numerical evaluations
    hbarc = flint.arb(HBARC_GEV_FM)
    chi_14_gev = flint.arb("0.0755")       # arXiv:2604.28035 Eq. (53): 75.5(5) MeV
    chi_14_err = flint.arb("0.0005")
    chi_gev4 = chi_14_gev**4
    chi_fm4 = chi_gev4 / hbarc**4
    b2_val = flint.arb("-0.29")            # arXiv:2604.28035 Eq. (53): -0.29(2)
    b4_val = flint.arb("-0.00028")         # -0.00028(7)

    # Also compare PNDME 2101.07230 chi_Q = (66(9)(4) MeV)^4
    chi_pndme_14 = flint.arb("0.066")
    chi_pndme_fm4 = (chi_pndme_14 / hbarc) ** 4

    # Single-time-slice vs global-Q SNR gain on RBC/UKQCD 24I (T = 64, a = 0.1105 fm)
    # Using eta'-like correlation mass from 2607.10606 Table II: m_1 = 0.923(37) GeV (24I-005 m_f=0.005)
    T_24I = 64
    a_24I_fm = flint.arb("0.1105")
    m_etap_gev = flint.arb("0.923")
    r_etap = (-(m_etap_gev * a_24I_fm / hbarc)).exp()
    var_ratio_uncorr = flint.arb(T_24I)
    var_ratio_corr = (
        flint.arb(T_24I) * (1 + r_etap) / (1 - r_etap)
        - 2 * r_etap * (1 - r_etap**T_24I) / (1 - r_etap) ** 2
    )
    # Also continuum limit L_t * m_etap / 2 approximation:
    Lt_fm = T_24I * a_24I_fm
    cont_var_ratio = Lt_fm * m_etap_gev / hbarc / 2  # Wait: int_{-inf}^{inf} e^{-m|t|} dt = 2/m => V_ratio = T*a / (2/m) = T*a*m/2!
    # Also test light-pion-loop pseudoscalar density (m_0 = 0.318 GeV, 2607.10606 Table II)!
    m_ps_gev = flint.arb("0.318")
    r_ps = (-(m_ps_gev * a_24I_fm / hbarc)).exp()
    var_ratio_ps = (
        flint.arb(T_24I) * (1 + r_ps) / (1 - r_ps)
        - 2 * r_ps * (1 - r_ps**T_24I) / (1 - r_ps) ** 2
    )
    # Wait: S_geom is Var(Q_global) / Var(q_slice), NOT the ideal independent ratio — check:
    # Var(q_slice) = 1, Var(sum q_t) = S_geom = T*(1+r)/(1-r) - ...!
    # So the TRUE variance ratio Var(Q_global) / Var(q_slice) IS S_geom (LARGER than T when adjacent slices are positively correlated)!
    # Check: if q_t is smoothed by correlation length xi = 1/m, then Var(Q_global) = T * (2 xi / a) * Var(q_slice),
    # WAIT: that assumes the signal Cov(O, Q_global) == Cov(O, q_slice)!
    # If instead the signal itself spans width w_sig = 2 xi / a slices (so summing w_sig slices gives w_sig * signal),
    # then the fair SNR^2 ratio is (T_eff / w_sig_eff) = (T*a) / (2/m) = T*a*m/2!
    # Compute BOTH exact ratios explicitly!
    snr_gain_fixed_signal_etap = var_ratio_corr.sqrt()
    # Fair matched-window (signal spread 2/m_etap) SNR^2 ratio = (L_t / (2/m_etap)):
    snr_gain_matched_etap = cont_var_ratio.sqrt()
    snr_gain_matched_ps = (Lt_fm * m_ps_gev / hbarc / 2).sqrt()
    snr_gain_uncorr = var_ratio_uncorr.sqrt()

    # 3. RMS |Q| = sqrt(chi_t * V_4) and excess kurtosis across published ensembles
    # Note: chiral suppression scales chi_t(m_pi) ~ chi_phys * (m_pi^2 / m_pi_phys^2) in LO ChPT for m_u = m_d << m_s!
    # We report BOTH the physical-point chi_t = (75.5 MeV)^4 benchmark AND LO-ChPT m_pi-scaled estimate (explicitly flagged).
    m_pi_phys = flint.arb("0.135")
    ensembles_q = [
        ("24I-005 (Blum/Liang)", 24, 64, "0.1105", "0.340", 1400),
        ("24I-010 (Blum/Liang)", 24, 64, "0.1105", "0.420", 1100),
        ("24I-020 (Blum/Liang)", 24, 64, "0.1105", "0.576", 523),
        ("Dragos M3 (410 MeV)", 32, 64, "0.0907", "0.4097", 444),
        ("Dragos A3 (660 MeV)", 28, 56, "0.0684", "0.6604", 650),
        ("ETMC phys (139 MeV)", 64, 128, "0.0801", "0.1390", 360),
        ("PNDME a12m310", 24, 64, "0.1207", "0.3102", 1013),
        ("PNDME a09m310", 32, 96, "0.0888", "0.3130", 2196),
        ("PNDME a06m135", 96, 192, "0.0570", "0.1356", 453),
    ]
    q_rows = []
    for name, Ls, Lt, a_s, mp_s, ncfg in ensembles_q:
        av = flint.arb(a_s)
        V4_fm4 = (flint.arb(Ls) * av) ** 3 * (flint.arb(Lt) * av)
        chiV_phys = chi_fm4 * V4_fm4
        rmsQ_phys = chiV_phys.sqrt()
        # LO-ChPT mass-scaled chi_t (rough scaling benchmark, explicitly flagged): chi_t(m_pi) ~ chi_phys * (m_pi/0.135)^2
        # capped at quenched pure-YM scale ~(180 MeV)^4
        mpv = flint.arb(mp_s)
        chi_scaled_gev4 = min(float(chi_gev4 * (mpv / m_pi_phys) ** 2), float(flint.arb("0.180") ** 4))
        chiV_scaled = flint.arb(str(chi_scaled_gev4)) / hbarc**4 * V4_fm4
        kurt_phys = -12 * b2_val / chiV_phys
        q_rows.append({
            "ensemble": name,
            "V4_fm4": arb_str(V4_fm4, 10),
            "rms_Q_at_chi75p5": arb_str(rmsQ_phys, 10),
            "rms_Q_LO_mpi_scaled_cap180": arb_str(chiV_scaled.sqrt(), 10),
            "excess_kurtosis_at_chi75p5": arb_str(kurt_phys, 10),
            "N_cfg": ncfg,
        })

    # 4. Exact Gaussian truncation bias E[Z^2 | |Z| <= c] - 1 for c = 1, 1.5, 2, 2.5, 3, 4
    trunc_rows = []
    for cs in ["1.0", "1.5", "2.0", "2.5", "3.0", "4.0"]:
        cm = mp.mpf(cs)
        prob_in = mp.erf(cm / mp.sqrt(2))
        phi_c = mp.exp(-cm**2 / 2) / mp.sqrt(2 * mp.pi)
        var_trunc = 1 - 2 * cm * phi_c / prob_in
        trunc_rows.append({
            "Q_max_over_rmsQ": cs,
            "prob_retained": mp_str(prob_in, 12),
            "relative_chi_t_bias": mp_str(var_trunc - 1, 12),
        })

    # 5. Exact O(theta_bar^3) linear-response truncation bound at experimental & benchmark theta_bar
    theta_checks = {}
    for ts in ["1e-11", "1e-10", "1e-4", "1e-2", "0.1", "0.2"]:
        tv = flint.arb(ts)
        rel_b = abs(2 * b2_val * tv**2)
        theta_checks[ts] = arb_str(rel_b, 10)

    # 6. Exact autocorrelation penalty on N_eff for tau_int = 1, 5, 20, 50, 200 (exponential topological freezing)
    ac_rows = []
    for ti in [1, 5, 20, 50, 200]:
        tiv = flint.arb(ti)
        ac_rows.append({
            "tau_int_cfg": ti,
            "err_inflation_sqrt_2tau": arb_str((2 * tiv).sqrt(), 10),
            "N_eff_per_1000_cfg": arb_str(flint.arb(1000) / (2 * tiv), 10),
        })

    return {
        "theorem": "T4_topological_sampling_and_freezing",
        "symbolic_checks": {
            "kappa2_eq_chiV": True,
            "kappa4_eq_minus_12_chiV_b2": True,
            "kappa6_eq_360_chiV_b4": True,
            "excess_kurtosis_minus_12b2_over_chiV": True,
            "theta3_rel_bias_minus_2b2_theta2": True,
            "gaussian_truncation_derivative_exact": True,
            "correlated_slice_sum_T4_exact": True,
            "ar1_tau_int_exact": True,
        },
        "topological_inputs": {
            "chi_14_gev_2604": arb_str(chi_14_gev, 8),
            "chi_14_err_gev_2604": arb_str(chi_14_err, 8),
            "chi_fm4_2604": arb_str(chi_fm4, 12),
            "chi_pndme_fm4_2101": arb_str(chi_pndme_fm4, 12),
            "b2_2604": arb_str(b2_val, 6),
            "b4_2604": arb_str(b4_val, 6),
        },
        "single_slice_snr_24I": {
            "T_lat": T_24I,
            "Lt_fm": arb_str(Lt_fm, 10),
            "m_etap_gev_2607_tbl2": arb_str(m_etap_gev, 8),
            "m_ps_gev_2607_tbl2": arb_str(m_ps_gev, 8),
            "var_ratio_uncorrelated_T": arb_str(var_ratio_uncorr, 10),
            "snr_gain_uncorrelated_sqrtT": arb_str(snr_gain_uncorr, 10),
            "var_ratio_global_over_slice_etap": arb_str(var_ratio_corr, 12),
            "snr_gain_fixed_signal_etap": arb_str(snr_gain_fixed_signal_etap, 10),
            "var_ratio_matched_window_etap": arb_str(cont_var_ratio, 12),
            "snr_gain_matched_window_etap": arb_str(snr_gain_matched_etap, 10),
            "var_ratio_global_over_slice_ps": arb_str(var_ratio_ps, 12),
            "snr_gain_matched_window_ps": arb_str(snr_gain_matched_ps, 10),
        },
        "ensemble_rms_Q": q_rows,
        "fixed_Qmax_truncation_bias": trunc_rows,
        "theta3_relative_bias_bound": theta_checks,
        "autocorrelation_N_eff": ac_rows,
        "status": "PASS",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    out_path = DATA_DIR / "results_t4.json"
    res = prove_t4()
    if args.generate:
        write_canonical_json(out_path, res)
        print(f"T4_GENERATED {out_path}")
    else:
        assert out_path.exists(), f"Missing {out_path}"
        saved = read_json(out_path)
        assert saved == res, "T4 mismatch against saved results_t4.json"
        print("T4_VERIFY=PASS")


if __name__ == "__main__":
    main()

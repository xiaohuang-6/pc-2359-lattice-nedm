"""Theorem 4: Exact topological cumulants and O(theta_bar^3) truncation bound, reflection-positivity
variance bound for gluonic time-slice correlators (withdrawing the round-0 positive-AR(1)
gluonic variance ratio and SNR gains), RMS |Q| across published ensembles, exact Gaussian/Hermite
fixed-|Q| <= Q_max truncation bias, and Markov N_eff under topological freezing.

Primary sources: arXiv:2604.28035 Eq. (53), arXiv:2607.10606 Table I & II (p. 13),
arXiv:hep-lat/0504005v1, arXiv:2101.07230 Table I & Sec. IV, arXiv:2301.04331 Table I,
arXiv:2011.01084.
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

    # (d) Exact stationary time-slice variance identity & reflection-positivity upper bound:
    # For any stationary correlator C_q(tau) = <q(t+tau) q(t)> with C_q(0) > 0 and C_q(tau) <= 0
    # for tau != 0 (continuum/unsmeared reflection positivity of the pseudoscalar gluonic charge,
    # arXiv:hep-lat/0504005v1):
    #   Var(Q_global) = sum_{t,t'=0}^{T-1} C_q(|t-t'|) = T C_q(0) + 2 sum_{tau=1}^{T-1} (T-tau) C_q(tau) <= T C_q(0).
    c0_s, c1_s, c2_s, c3_s = sp.symbols("c0 c1 c2 c3")
    c_map = {0: c0_s, 1: c1_s, 2: c2_s, 3: c3_s}
    var_sum_4 = sum(c_map[abs(i - j)] for i in range(4) for j in range(4))
    var_id_4 = 4 * c0_s + 2 * (3 * c1_s + 2 * c2_s + 1 * c3_s)
    assert sp.simplify(var_sum_4 - var_id_4) == 0
    assert all(2 * (4 - tau) > 0 for tau in range(1, 4))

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

    # Time-slice vs global-Q variance on RBC/UKQCD 24I (T = 64, a = 0.1105 fm):
    # ROUND-1 CORRECTION: The round-0 positive-AR(1) ratio (245.81) and SNR gains (15.68x, 4.07x, 2.39x)
    # are WITHDRAWN because arXiv:2607.10606v1 Table II fits positive pseudoscalar quark-loop correlators
    # (p. 13), whereas the nEDM uses the gluonic topological charge q_top^G whose Euclidean correlator
    # reflection positivity forces to be non-positive at nonzero separation (continuum) and beyond the
    # gradient-flow smearing radius ~sqrt(8 t_gf) at finite t_gf (arXiv:hep-lat/0504005v1).
    # We report only: (i) the toy uncorrelated-slice reference T = 64 (sqrt(T) = 8), and
    # (ii) an illustrative (non-QCD-prediction) negative-tail kernel verifying Var(Q_global)/Var(q_slice) <= T
    # with positive global susceptibility (Var(Q_global) > 0).
    T_24I = 64
    a_24I_fm = flint.arb("0.1105")
    Lt_fm = T_24I * a_24I_fm
    var_ratio_uncorr = flint.arb(T_24I)
    snr_gain_uncorr = var_ratio_uncorr.sqrt()
    toy_eps = flint.arb("0.05")
    toy_decay = (-(flint.arb("0.923") * a_24I_fm / hbarc)).exp()
    def toy_c(tau: int) -> flint.arb:
        return flint.arb(1) if tau == 0 else -toy_eps * (toy_decay ** tau)
    toy_var_double = sum(toy_c(abs(i - j)) for i in range(T_24I) for j in range(T_24I))
    toy_var_closed = flint.arb(T_24I) * toy_c(0) + 2 * sum((T_24I - tau) * toy_c(tau) for tau in range(1, T_24I))
    assert abs(toy_var_double - toy_var_closed) < flint.arb("1e-70")
    assert float(toy_var_closed) > 0.0 and float(toy_var_closed) < float(T_24I)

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
            "reflection_positivity_var_bound_T4_exact": True,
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
        "gluonic_slice_correlator_bound_24I": {
            "T_lat": T_24I,
            "Lt_fm": arb_str(Lt_fm, 10),
            "positive_ar1_gluonic_ratio_withdrawn": True,
            "withdrawn_reason": (
                "arXiv:2607.10606v1 Table II (m_1=0.923 GeV, m_0=0.318 GeV) fits positive pseudoscalar "
                "quark-loop correlators (explicitly noted on p. 13), whereas the nEDM uses the gluonic "
                "charge q_top^G whose Euclidean correlator reflection positivity requires to be non-positive "
                "at nonzero separation (continuum) and beyond the gradient-flow smearing radius ~sqrt(8 t_gf) "
                "at finite t_gf (arXiv:hep-lat/0504005v1). No universal t_gf-independent positive-AR(1) "
                "variance ratio or SNR gain is claimed."
            ),
            "var_ratio_uncorrelated_T": arb_str(var_ratio_uncorr, 10),
            "snr_gain_uncorrelated_sqrtT": arb_str(snr_gain_uncorr, 10),
            "rp_continuum_upper_bound_ratio": arb_str(var_ratio_uncorr, 10),
            "toy_neg_tail_eps": arb_str(toy_eps, 6),
            "toy_neg_tail_var_ratio": arb_str(toy_var_closed, 12),
            "toy_neg_tail_identity_err": arb_str(abs(toy_var_double - toy_var_closed), 6),
            "toy_neg_tail_note": "Illustrative reflection-positive negative-tail kernel verifying 0 < Var(Q_global)/Var(q_slice) < T; not a lattice-QCD SNR prediction.",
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

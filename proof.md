# Certified Systematics, Non-Hermitian GEVP, Chiral/FV Conditioning, Topological Sampling, and Benchmark Audit for $\theta$-Induced Nucleon EDMs (`PC-2359`)

**Status:** Partial result (analytical theorems, certified 80-dps numerical audits, synthetic HPC benchmark verification, and dynamic primary-source audit). Physical-point lattice-QCD simulations of $\partial d_n/\partial\bar\theta$ and $\partial d_p/\partial\bar\theta$ at $\bar\theta=0$ with controlled continuum ($a\to 0$), infinite-volume ($L\to\infty$), excited-state, and topological-sampling extrapolations remain **open**.

**Relation to prior submissions:** We note the open competing submission [OpenRSI-Foundation/physics-commons#11423](https://github.com/OpenRSI-Foundation/physics-commons/issues/11423) (`needs-changes`), which studies LO HBChPT CDER sphere/slab truncation kernels, `arXiv:2101.07230` Eq. (D1), and Schwinger proper-time shifts using figure-read inputs. Our work is **completely independent and complementary**: we use **only verbatim printed table entries** (zero figure digitization), avoid claiming LO ChPT validity at $m_\pi = 340\text{–}576\,\mathrm{MeV}$, and deliver distinct certified theorems on Euclidean parity-mixing leakage, non-Hermitian GEVP exceptional points and Richardson $E_z\to 0$ extrapolation, chiral Gram conditioning and model-form spread, Guo–Meißner $p$-regime FV corrections across 12 lattice boxes, topological cumulant/truncation/freezing bounds (with reflection-positivity constraint on gluonic time-slice correlators), a full live-rerun 32,768-row ($1.074\times 10^9$-sample) Gauss–Markov GLS audit of our synthetic benchmark, and a dynamic primary-source errata audit across 18 arXiv PDFs.

---

## Theorem 1 — Euclidean Parity-Mixing $SO(2)$ Rotation, $\alpha_1=\alpha_5$ Dictionary, $Q^2\to 0$ Leakage, and $\gamma_4\Sigma_z$ Cancellation

Using the Euclidean Dirac basis of `arXiv:2607.10606v1` Appendix B ($\{\gamma_\mu,\gamma_\nu\}=2\delta_{\mu\nu}$, $\gamma_5=\gamma_1\gamma_2\gamma_3\gamma_4$, $\sigma_{\mu\nu}=[\gamma_\mu,\gamma_\nu]/(2i)$), `src/prove_t1_mixing.py` proves symbolically in SymPy 1.14.0:

1. **Exact $SO(2)$ tensor mixing:** Under $u_\theta = e^{i\alpha_5\gamma_5} u$, $\bar u_\theta = \bar u e^{i\alpha_5\gamma_5}$, the Dirac ($\gamma_\mu$) and anapole ($\gamma_\mu\gamma_5$) vertices are strictly invariant ($e^{i\alpha_5\gamma_5}\gamma_\mu e^{i\alpha_5\gamma_5}=\gamma_\mu$), while $[\gamma_5,\sigma_{\mu\nu}]=0$ rotates $(F_2, F_3)$ by an orthogonal matrix $R(2\alpha_5)\in SO(2)$ with $\det R = 1$ and invariant norm $F_2^2 + F_3^2$ (80-dps Arb test at $\alpha=0.137\,\mathrm{rad}$, $F_2=-1.91304273$, $F_3=0.0028$: $\tilde F_2=-1.840921451465$, $\tilde F_3=0.520335023174$, norm error `0e-79`; C++17 `1.33e-15`).
2. **Exact $\alpha_1 = \alpha_5$ convention dictionary:** With $p_i=(0,0,0,im)$, $p_f=(p_{f,1},0,0,iE_f)$, $Q^2 = 2m(E_f-m)$, $P_{i,f}=(-i\not p_{i,f}+m)/(2m)$, and $\Gamma_e=(1+\gamma_4)/2$, we verify $\mathrm{Tr}[\Gamma_e M^{(2)}(0)] = 2$ and
$$\alpha_1 \equiv \frac{\mathrm{Tr}[\gamma_5 M^{(2)Q}]}{2\,\mathrm{Tr}[\Gamma_e M^{(2)}]} = \frac{4\alpha_5}{4} = \alpha_5.$$
For the Euclidean current $\Gamma_\mu = \gamma_\mu F_1 - \frac{\sigma_{\mu\nu}q_\nu}{2m}(F_2 - iF_3\gamma_5)$, the CP-even ratio obeys $\frac{m}{2E_f}\mathrm{Tr}[\Gamma_e P_f W_{\mathrm{even}} P_i] = \frac{E_f+m}{2E_f}G_E(Q^2)$ with $G_E = F_1 - \frac{Q^2}{4m^2}F_2$. Putting the mixing phase **outside** on the external nucleon spinors adds $\alpha_1 G_E(Q^2)$ (coefficient $1$) to $R_3^{Q,\mathrm{EM1}}$ (matching `arXiv:2301.04331` Eq. (71)), whereas placing $\gamma_5$ **inside** on $W_{\mathrm{even}}$ cancels $F_1$ and shifts $F_3 \mapsto F_3 - 2\alpha_1 F_2$ (matching `arXiv:2411.15198` Eq. (12) and `arXiv:1701.07792` Eq. (25)).
3. **Neutral vs charged $\alpha_1$-bias leakage:** Solving `arXiv:2301.04331` Eq. (2) with biased $\hat\alpha_1 = \alpha_1 + \delta\alpha_1$ yields
$$\delta F_3(Q^2) = -\frac{\delta\alpha_1}{1 + Q^2/(4m_N^2)}\,G_E(Q^2).$$
At $Q^2=0$, the neutron is protected ($G_{E,n}(0)=0$), while the proton suffers linear bias
$$\left|\frac{\delta d_p}{\delta\alpha_1}\right| = \frac{\hbar c}{2m_p} = 0.105154455136\,\mathrm{fm}/\mathrm{rad}$$
(so $\delta\alpha_1 = 0.01$ shifts $d_p$ by $1.052\times 10^{-3}\,e\cdot\mathrm{fm}$, **27.7%** of $\chi$QCD's $d_p = 3.8\times 10^{-3}\,e\cdot\mathrm{fm}$). By contrast, omitting the $2\alpha_5 F_2$ vertex subtraction shifts $d_N$ by $2\times 0.105154 F_2\,\delta\alpha_5$ (`-0.004018 e fm` for the neutron at $\alpha_5=0.01$). Using $G_{E,n}(Q^2)\simeq -\frac{1}{6}\langle r_E^2\rangle_n Q^2$ with PDG 2024 $\langle r_E^2\rangle_n = -0.1155\,\mathrm{fm}^2$, the neutron $Q^2$-slope shifts by
$$\left.\frac{\partial(\delta d_n)}{\partial Q^2}\right|_{Q^2=0} = \frac{\delta\alpha_1\,\langle r_E^2\rangle_n}{12 m_n \hbar c} = -0.051914328787\,\frac{e\cdot\mathrm{fm}}{\mathrm{GeV}^2}\cdot\delta\alpha_1,$$
leaving `-9.83e-5` (at $Q^2=0.2\,\mathrm{GeV}^2$), `-1.87e-4` ($0.4\,\mathrm{GeV}^2$), and a linear-extrapolation curvature residual of `-1.00e-5 e fm` at $\delta\alpha_1 = 0.01$.
4. **Background-field $\gamma_4\Sigma_z$ cancellation (`arXiv:2607.10606v1` Eqs. (12)–(13)):** Symbolic 4×4 traces prove that $T_+^{S_z}=\frac{1+\gamma_4}{2}(1+\Sigma_z)$ retains the $t$-independent $\alpha_5\kappa$ contamination term, whereas $\gamma_4\Sigma_z$ annihilates it identically while preserving the exact slope $-2i d_n$ in $t$.

---

## Theorem 2 — Non-Hermitian $S$-Pseudo-Hermitian GEVP, Exceptional Points, Richardson $E_z\to 0$ Extrapolation, and ABJ Spectral Identity

Analyzing the Euclidean background-electric-field Hamiltonian of `arXiv:2607.10606v1` Sec. II.C–E and Appendix C, `src/prove_t2_gevp.py` proves:

1. **Verification of `arXiv:2607.10606v1`'s $S$-pseudo-Hermitian structure and exact all-orders overlap:** **Already established in `arXiv:2607.10606v1` (Eq. (35) and Appendix C, Eqs. (C1)–(C4), (C8)–(C11)):** $H = -\frac{\Delta\varepsilon}{2}\sigma_3 + i\alpha_{\mathcal{E}}\sigma_2$ satisfies $SHS^{-1}=H^\dagger$ with $S=\mathrm{diag}(1,-1)$, giving a real-or-complex-conjugate-pair spectrum (real eigenvalues $\lambda_\pm = \pm\frac{1}{2}\sqrt{\Delta\varepsilon^2 - 4\alpha_{\mathcal{E}}^2}$ with **gap attraction** below the exceptional point $\alpha_{\mathcal{E}}^{\mathrm{EP}}=\Delta\varepsilon/2$), the left-right eigenvector relation $v_L=Sv_R$ (and conjugation pairing for complex-conjugate pairs), rank-1 idempotent spectral projectors $P_\pm^2 = P_\pm$, $P_+P_-=0$, $P_++P_-=I$, and perturbative bi-orthogonality / $\mathcal{O}(\mathcal{E}_z)$ right-eigenvector overlap. **What Theorem 2 adds beyond `arXiv:2607.10606v1`:** machine-checked SymPy/Arb proofs of those identities including the **exact all-orders** right-eigenvector overlap $v_{R,0}^\top v_{R,1}/\|v_{R,0}\|^2 = 2\alpha_{\mathcal{E}}/\Delta\varepsilon$, together with items 2–5 below (exact closed-form two-level Feynman–Hellmann parity-odd response, quantitative 24I exceptional-point fractions and $P$-wave $N\pi$ thresholds, 2-point Richardson $E_z\to 0$ extrapolation of Table III, and symbolic ABJ Eq. (58) check).
2. **Exact Feynman–Hellmann parity-odd response:** Adding Hermitian $V_\theta = ic_\theta\sigma_2$ gives $\lambda_0 = -\sqrt{\Delta\varepsilon^2/4 - (a_{\mathcal{E}}+ic_\theta)^2}$, yielding
$$\left.\frac{\partial\lambda_0}{\partial c_\theta}\right|_{c_\theta=0} = \frac{i(2a_{\mathcal{E}}/\Delta\varepsilon)}{\sqrt{1 - 4a_{\mathcal{E}}^2/\Delta\varepsilon^2}} \implies \frac{d_n^{\mathrm{eff}}(a_{\mathcal{E}})}{d_n(0)} = 1 + \frac{2a_{\mathcal{E}}^2}{\Delta\varepsilon^2} + \frac{6a_{\mathcal{E}}^4}{\Delta\varepsilon^4} + \mathcal{O}(a_{\mathcal{E}}^6).$$
In the pure two-level model, $O(\mathcal{E}_z^2)$ corrections are strictly **positive** (enhancing $|d_n^{\mathrm{eff}}|$ at larger $|\mathcal{E}_z|$).
3. **Exceptional-point proximity on RBC/UKQCD $24^3\times 64$ ($a=0.1105\,\mathrm{fm}$, $a^{-1}=1.785\,\mathrm{GeV}$):** With $\mathcal{E}_0 = \frac{6\pi}{24\cdot 64}a^{-2} = 0.039101\,\mathrm{GeV}^2$ and $|D_{01}| = \sqrt{2\pi\alpha_E\Delta m/e^2} = 0.456441\,\mathrm{fm}$ ($\alpha_E=1.2\times 10^{-3}\,\mathrm{fm}^3$, $\Delta m=0.5\,\mathrm{GeV}$), we obtain $a_{\mathcal{E}}(|n_z|=1)=0.090445\,\mathrm{GeV}$ and $a_{\mathcal{E}}(|n_z|=2)=0.180890\,\mathrm{GeV}$:
   - Against $\Delta m = 0.5\,\mathrm{GeV}$: $2a_{\mathcal{E}}/\Delta m = 0.3618$ ($|n_z|=1$) and $0.7236$ ($|n_z|=2$), shrinking the gap to `0.9323` and `0.6903` of $\Delta m$ and predicting **`+35.06%`** enhancement in $|d_2|/|d_1|-1$.
   - Against $N^*(1535)$ ($\Delta m = 0.596\,\mathrm{GeV}$): `0.3038` and `0.6076`.
   - Lowest nonzero $P$-wave momentum on $L=2.652\,\mathrm{fm}$ is $p_1=2\pi/L=0.4675\,\mathrm{GeV}$, giving benchmark $E_{N\pi}(p_1)-m_N = 0.6880\,\mathrm{GeV}$ (`24I-005`), $0.7384\,\mathrm{GeV}$ (`24I-010`), $0.8517\,\mathrm{GeV}$ (`24I-020`), larger than the naive rest-frame $m_\pi$ gap (at which $2a_{\mathcal{E}}(2)/m_\pi = 1.064$ would exceed the EP if $D_{01}$ were unchanged).
   - Polarizability bias on $\kappa^{\mathrm{est}}$ (`arXiv:2607.10606v1` Eq. (D2)): $|\Delta\kappa^{\mathrm{est}}| = 2m_N^2|D_{01}|/\Delta m = 8.168$ ($4.27\,|\kappa_n|$).
4. **Two-point Richardson extrapolation of verbatim `arXiv:2607.10606v1` Table III:** Canceling $\mathcal{O}(\mathcal{E}_z^2)$ via $d_n^{\mathrm{Rich}} = (4d_n(1)-d_n(2))/3$ (residual $-4c_4\mathcal{E}_0^4$):

| Ensemble ($m_\pi$) | Fit $(|n_z|=1 / 2)$ | $d_n(1)$ [$e\cdot\mathrm{fm}$] | $d_n(2)$ [$e\cdot\mathrm{fm}$] | $d_n^{\mathrm{Rich}}$ [$e\cdot\mathrm{fm}$] | $|d_2|/|d_1|-1$ | $\sigma_{\mathrm{tot}}^{\mathrm{Rich}}$ ($\rho_{12}=0/0.5/0.9$) |
| --- | --- | --- | --- | --- | --- | --- |
| `24I-020` (576 MeV) | `(8,9,10)a` / `(9,10,11)a` | `-0.0109` | `-0.0122` | `-0.01047` | `+11.93%` | `0.00211 / 0.00191 / 0.00172` |
| `24I-010` (420 MeV) | `(8,9,10)a` / `(8,9,10)a` | `-0.0152` | `-0.0141` | `-0.01557` | **`-7.24%`** | `0.00152 / 0.00137 / 0.00124` |
| `24I-005` (340 MeV) | `(8,9,10)a` / `(9,10,11)a` | `-0.0128` | `-0.0115` | `-0.01323` | `-10.16%` | `0.00177 / 0.00150 / 0.00124` |

Crucially, on `24I-010` both field strengths use the **same** fit window `(8,9,10)a`, yet $|d_2|<|d_1|$ ($-7.24\%$, $z=1.09$ at $\rho_{12}=0.5$ total, $2.15$ at $\rho_{12}=0.9$), opposite in sign to pure two-level gap attraction (`+35.06%`). Thus higher opposite-parity states or correlated fluctuations are active; `24I-005` and `24I-020` additionally confound $\mathcal{E}_z$ with a changed fit window.
5. **ABJ temporal-axial spectral identity (`arXiv:2607.10606v1` Eq. (58)):** $\partial_\tau e^{-E_n(t_f-\tau)-E_m\tau} = (E_n-E_m)e^{-E_n(t_f-\tau)-E_m\tau}$ vanishes identically for $E_n=E_m$ and integrates over $[0,t_f]$ to the exact boundary residual $e^{-E_m t_f}-e^{-E_n t_f}$.

---

## Theorem 3 — Chiral Conditioning, 4-Ansatz Model Spread, Guo–Meißner FV Corrections, and Correlation-Aware Compatibility

Using **only verbatim printed table values** (zero figure digitization), `src/prove_t3_chiral_fv.py` establishes:

1. **Exact 80-dps reproduction & conditioning of `arXiv:2607.10606v1` Eq. (79)** ($d_n/\bar\theta = c_0 m_\pi^2 + c_1 m_\pi^2\ln(m_\pi^2/m_{N,\mathrm{phy}}^2)$, 3 points, 1 dof):
   - $|n_z|=1$ (stat): $c_0 = +0.04404(985)$, $c_1 = +0.07909(787)$ $e\cdot\mathrm{fm}/\mathrm{GeV}^2$, $\mathrm{corr}(c_0,c_1)=0.9600$, Gram $\kappa_2 = 51.59$, $\chi^2/\mathrm{dof}=0.610$, leverages `(0.976, 0.557, 0.467)` for `(576, 420, 340 MeV)` — **nearly half of the 2-parameter trace resides on the heaviest 576 MeV point**.
   - At $m_{\pi^\pm}=139.57\,\mathrm{MeV}$: **`-0.005016(404)`** $e\cdot\mathrm{fm}$ (reproducing printed `-0.0050(4)`). At $m_{\pi^0}=134.98\,\mathrm{MeV}$: **`-0.004788(387)`** $e\cdot\mathrm{fm}$ (`4.77%` shift between neutral and charged pion mass!).
   - $|n_z|=2$ (stat): $c_0=+0.02511(910)$, $c_1=+0.06383(688)$, $\kappa_2=52.77$, $\chi^2/\mathrm{dof}=0.635$, $d_n(139.57)=-0.004251(344)$ (reproducing `-0.0043(3)`).
   - Joint Richardson chiral fit at $m_{\pi^0}=134.98\,\mathrm{MeV}$: `-0.00501(61)` ($\rho_{12}=0$), `-0.00499(53)` ($\rho_{12}=0.5$), `-0.00497(48)` ($\rho_{12}=0.8$).
2. **Goodness-of-fit-filtered chiral ansatz comparison (`|nz|=1`, total errors, $m_\pi = 135\,\mathrm{MeV}$):**
   We do **not** treat a fixed LO HBChPT coefficient as a valid test of QCD at $m_\pi = 340\text{–}576\,\mathrm{MeV}$, and **following revision-2 review we withdraw the round-0/1 4-ansatz spread (`0.003702 e fm`, `4.1×` Blum's total error)** because M2 and M3 fail goodness-of-fit on 2 dof:
   - **Well-fitting ($p \ge 0.05$):**
     - M1 (free Eq. 79 with chiral log): `-0.004758(443)` ($\chi^2 = 0.511$, $\mathrm{dof}=1$, $p = 0.475$)
     - M4 (analytic quadratic $c_0 m_\pi^2 + c_2 m_\pi^4$, no chiral log): `-0.002599(194)` ($\chi^2 = 0.068$, $\mathrm{dof}=1$, $p = 0.794$)
   - **Rejected ($p < 0.05$, excluded from spread):**
     - M2 (fixed $c_1^{\mathrm{LO}} = 0.03264$ from $\bar g_0/\bar\theta = -17.2\times 10^{-3}$, `arXiv:2609.00620` Eqs. (5.8),(5.18)): `-0.002596(65)` ($\chi^2 = 24.80$, $\mathrm{dof}=2$, $p = 4.13\times 10^{-6}$); with $\bar g_0/\bar\theta = -15.5\times 10^{-3}$ (`arXiv:2411.15198` Eq. (25)): `-0.002444(65)` ($\chi^2 = 28.34$, $\mathrm{dof}=2$, $p = 7.03\times 10^{-7}$)
     - M3 (linear $c_0 m_\pi^2$): `-0.001056(65)` ($\chi^2 = 71.73$, $\mathrm{dof}=2$, $p = 2.65\times 10^{-16}$)
   Restricting strictly to the two ansätze that describe Table III (`M1` vs `M4`), the central-value spread is **`0.002159 e fm`** (**`2.41×`** the published total uncertainty `0.000894 e fm`), showing that these 3 heavy-pion points alone cannot distinguish Eq. (79)'s chiral log from an analytic quadratic extrapolation.
3. **Dragos et al. (`arXiv:1902.03254`) Table 6 continuum check ($m_\pi\approx 680\,\mathrm{MeV}$):** Constant fits yield $d_n=-0.00367(96)$ ($\chi^2/2=2.94$) and $d_p=0.00229(131)$ ($\chi^2/2=2.23$); linear-in-$a^2$ fits give $d_n(0)=-0.00091(248)$ ($\chi^2/1=1.49$) and $d_p(0)=-0.00243(351)$ ($\chi^2/1=0.13$).
4. **Guo–Meißner (`arXiv:1210.5887`) $p$-regime finite-volume shifts:** Verified via Schwinger integral $\int_0^\infty t^{-1}e^{-t-z^2/(4t)}dt = 2K_0(z)$ (60-dps rel err `0.0`) and symbolic IR-regularization saddle $y_c = M_\pi^2/(2m_N^2)$, $L(M_\pi-C_{\min}) = LM_\pi^3/(8m_N^2)+\mathcal{O}(M_\pi^5)$. Evaluating $\delta_L[d_n^{\mathrm{LO}}] = -2c_1^{\mathrm{LO}} M_\pi^2\sum_{\vec n\neq 0}K_0(LM_\pi|\vec n|)$ (making $d_n$ more negative; C++17 parity at $m_\pi L=4$: `sum_K0 = 0.0951482794822`):

| Ensemble | $m_\pi$ [GeV] | $L$ [fm] | $m_\pi L$ | $\delta_L[d_n^{\mathrm{LO}}]$ [$e\cdot\mathrm{fm}$] | Frac. of LO loop ($\mu=1\,\mathrm{GeV}$) | NLO/LO asym. Eq. (4.6) |
| --- | --- | --- | --- | --- | --- | --- |
| `24I-005` | 0.3400 | 2.6520 | 4.5695 | `-3.52e-4` | `8.06%` | `1.27` |
| `24I-010` | 0.4200 | 2.6520 | 5.6446 | `-1.50e-4` | `3.54%` | `1.67` |
| `24I-020` | 0.5760 | 2.6520 | 7.7412 | `-2.69e-5` | `2.40%` | `2.87` |
| `ETMC phys` | 0.1390 | 5.1264 | 3.6111 | `-1.99e-4` | `10.72%` | `0.68` |
| `PNDME a06m135` | 0.1356 | 5.4720 | 3.7603 | `-1.56e-4` | `8.66%` | `0.68` |
| `Benchmark` | 0.1380 | 5.7196 | 4.0000 | `-1.18e-4` | `6.43%` | `0.71` |

The Eq. (4.6) NLO/LO ratio exceeding `1` at $m_\pi \ge 310\,\mathrm{MeV}$ flags that LO $p$-regime FV formulae cannot be trusted blindly at heavy pion masses.
5. **Correlation-aware FF-vs-BF compatibility $z(\rho)$ & Abel (2020) $|\bar\theta|$ bounds:**
   - `Blum2026 vs Liang2023` ($d_n$, $|\Delta|=0.00352$): `3.68σ` ($\rho=0$), `4.50σ` ($\rho=0.5$), `5.37σ` ($\rho=0.8$), `5.80σ` ($\rho=0.9$).
   - `Blum2026 vs Dragos2021` ($d_n$, $|\Delta|=0.00348$): `3.05σ` ($\rho=0$), `4.25σ` ($\rho=0.5$), `6.48σ` ($\rho=0.8$), `8.67σ` ($\rho=0.9$).
   - `Liang2023 vs Dragos2021`: `0.051σ` ($d_n$, $\rho=0$), `1.60σ` ($d_p$, $\rho=0$).
   - `Blum2026 vs Bhattacharya2021`: `0.094σ` (no-$N\pi$), `0.404σ` (with-$N\pi$) at $\rho=0$ (both dominated by PNDME's large systematic errors).
   - Mapping $|d_n| < 1.8\times 10^{-26}\,e\cdot\mathrm{cm}$ (`arXiv:2001.11966`, 90% CL) gives $|\bar\theta|$ central / $1\sigma$-conservative limits: `1.22e-10 / 1.58e-10` (`Liang2023`), `1.18e-10 / 2.22e-10` (`Dragos2021`), `6.21e-11 / 9.00e-11` (`GuoMeissner2012`), `3.60e-11 / 4.38e-11` (`Blum2026`).

---

## Theorem 4 — Topological Sampling Variance, RMS $|Q|$, Truncation Bias, Freezing $N_{\mathrm{eff}}$, and $\mathcal{O}(\bar\theta^3)$ Bound

Using `arXiv:2604.28035` Eq. (53) ($\chi_t^{1/4} = 75.5(5)\,\mathrm{MeV}$, $b_2=-0.29(2)$, $b_4=-0.00028(7)$), `arXiv:2607.10606v1` p. 13 (Table II & Fig. 5), and `arXiv:hep-lat/0504005v1`, `src/prove_t4_topology.py` proves:

1. **Exact cumulants & $\mathcal{O}(\bar\theta^3)$ truncation:** From $\ln Z(\bar\theta)/Z(0) = -\frac{1}{2}\chi_t V\bar\theta^2(1+b_2\bar\theta^2+b_4\bar\theta^4)$, we verify $\kappa_2=\chi_t V$, $\kappa_4=-12\chi_t V b_2$, $\kappa_6=360\chi_t V b_4$, excess kurtosis $-12b_2/(\chi_t V)$, and relative $\mathcal{O}(\bar\theta^2)$ linear-response truncation error $|2b_2\bar\theta^2|$: `5.8e-23` ($|\bar\theta|=10^{-11}$), `5.8e-21` ($10^{-10}$), `5.8e-5` ($0.01$), `0.58%` ($0.1$), and **`2.32%`** ($0.2$).
2. **Reflection-positivity bound on gluonic time-slice correlators (*round-1 withdrawal of positive-AR(1) ratio and SNR gains*):** The round-0 positive-AR(1) variance ratio (`245.81`) and derived SNR gains (`15.68×`, `4.07×`, `2.39×`) are **withdrawn**. As `arXiv:2607.10606v1` explicitly notes on p. 13, its Table II fit ($m_1 = 0.923\,\mathrm{GeV}$, $m_0 = 0.318\,\mathrm{GeV}$, Eq. (54)) applies to the **pseudoscalar quark-loop correlator**, which is positive everywhere, whereas the nEDM calculation in Table III uses the **gluonic** topological charge density $q_{\mathrm{top}}^G(t_{\mathrm{gf}}, t)$. By Euclidean reflection positivity (`arXiv:hep-lat/0504005v1`, Horváth et al. 2005), the continuum/unsmeared gluonic correlator $C_q(\tau) = \langle q(\tau)q(0)\rangle$ is **non-positive at all nonzero separations** ($\tau \neq 0$), and at finite gradient-flow time $t_{\mathrm{gf}} > 0$ it is non-positive beyond the smearing radius $\sim\sqrt{8t_{\mathrm{gf}}}$, so $\mathrm{Var}(q_{\mathrm{slice}})$ depends on $t_{\mathrm{gf}}$ and no universal positive-AR(1) variance ratio or SNR gain follows. Symbolically (verified in SymPy at $T=4$ and 80-dps Arb/C++17 at $T=64$), for any stationary correlator satisfying $C_q(0)>0$ and $C_q(\tau)\le 0$ for $\tau\neq 0$,
$$\mathrm{Var}(Q_{\mathrm{global}}) = T C_q(0) + 2\sum_{\tau=1}^{T-1}(T-\tau)C_q(\tau) \le T C_q(0) = T\,\mathrm{Var}(q_{\mathrm{slice}}),$$
with equality ($T=64$ on 24I, toy $\sqrt{T}=8.00\times$) only for strictly uncorrelated slices. An illustrative negative-tail kernel ($C_q(0)=1$, $C_q(\tau)=-0.05\,e^{-0.923\,|\tau|a/\hbar c}$ for $\tau\ge 1$, giving $\chi_t V > 0$) yields ratio `54.9093239489` (`< 64`, Arb identity error `0e-75`) in `data/results_t4.json`, purely verifying this algebraic upper bound (not as a lattice-QCD SNR prediction).
3. **Ensemble RMS $|Q|$ & excess kurtosis:** At physical $\chi_t=(75.5\,\mathrm{MeV})^4$, $\sqrt{\chi_t V_4}$ spans `0.759` (`Dragos A3`) and `1.681` (`24I`) to `5.441` (`ETMC phys`) and `6.199` (`PNDME a06m135`). Under LO-ChPT mass scaling capped at $(180\,\mathrm{MeV})^4$, `24I-020` reaches `7.174`.
4. **Fixed-$|Q|\le Q_{\max}$ truncation bias in $\chi_t$:** Exact Gaussian formula $\mathbb{E}[Z^2\mid |Z|\le c] - 1 = -2c\phi(c)/(2\Phi(c)-1)$ gives **`-70.89%`** ($c=1.0$), **`-22.63%`** ($c=2.0$), **`-2.67%`** ($c=3.0$), **`-0.107%`** ($c=4.0$).
5. **Topological freezing $N_{\mathrm{eff}}$ penalty:** For AR(1) $\tau_{\mathrm{int}}=\frac{1+\rho}{2(1-\rho)}$, $N_{\mathrm{eff}}=N/(2\tau_{\mathrm{int}})$ collapses from `500` ($\tau_{\mathrm{int}}=1$) to `100` ($5$), `25` ($20$), `10` ($50$), and **`2.5`** ($\tau_{\mathrm{int}}=200$) effective samples per 1,000 configurations ($20\times$ error inflation).

---

## Theorem 5 — Exact Analytical Theory & 32,768-Row Audit of the Synthetic HPC Benchmark (`solve.cpp`) + Next-Gen Target Budget

We committed the exact benchmark generator and datasets in-repo (`benchmark/solve.cpp`, SHA-256 `4200b905...ced71d`, and `benchmark/results_0..3.json`) and upgraded `src/prove_t5_pivot_audit.py --verify` to rerun the full audit across all four output arrays (`32,768` rows × `32,768` correlated pseudoexperiments = **`1,073,741,824` samples**) live inside `./verify.sh`:

1. **Exact noise model & Gauss–Markov GLS dominance:** On $l_j\in\{4,6,8,10\}$ with $w_j=\sigma e^{0.24(l_j-4)}$ and $0.6z + 0.8g_j$ ($\mathrm{Var}=1$, $\rho=9/25=0.36$), unweighted OLS satisfies exact unbiasedness ($\sum c_j=1$, $\sum c_j u_j=0$) at $h=\delta$, while the optimal GLS weights $c^{\mathrm{GLS}}=\Sigma^{-1}A(A^\top\Sigma^{-1}A)^{-1}e_1$ **strictly reduce variance on every row (`32,768/32,768`)** by **`1.688×–1.771×`** (median `1.699×`).
2. **Exact benchmark verification across all 4 noise levels:**

| Task | $\sigma$ | Plat. var ratio (emp/exact) | OLS var ratio (emp/exact) | OLS $z$-mean / $z$-std | Cubic resid. std (true `0.002`) | GLS wins | GLS var red. (min–max) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `0.003` | `1.000061` | `1.000033` | `+0.0042 / 1.0037` | `0.002002` | `8192/8192` | `1.688x–1.770x` |
| 1 | `0.006` | `0.999985` | `0.999954` | `-0.0059 / 1.0063` | `0.002012` | `8192/8192` | `1.688x–1.771x` |
| 2 | `0.012` | `1.000111` | `1.000157` | `+0.0201 / 0.9935` | `0.002006` | `8192/8192` | `1.688x–1.770x` |
| 3 | `0.024` | `0.999984` | `1.000026` | `+0.0034 / 1.0105` | `0.001962` | `8192/8192` | `1.688x–1.771x` |

The empirical variance-ratio standard deviations (`0.00776–0.00790`) match the exact $\chi^2_{R-1}$ sampling standard error $\sqrt{2/32767} = 0.007813$. On the deterministic benchmark row ($\delta=0.22, h=0.25, s=0.15, \mathrm{off}=0.0025, a=0.05, b=-0.015, \sigma=0.006$), exact RMSE drops from `0.176979` (plateau) and `0.159107` (OLS) to **`0.124618`** (GLS), verified by C++17 200k-sample MC replay (`0.177294 / 0.159307 / 0.124681`).
3. **Explicit limitations of the synthetic benchmark:** No QCD gauge ensembles, renormalization, chiral extrapolation, or finite-volume physics; fixed $\rho=0.36$; unweighted OLS; fixed synthetic cubic offset $0.5\,x\,\mathrm{scale}^3 + \mathcal{N}(0,0.002^2)$ unrelated to Theorem 2's polarizability gap; and unstored per-row $(a,b)$ draws prevent per-row bias replay (only exact nuisance-independent variances and offset distributions are auditable per row).
4. **Next-generation `$3\times 10^{-28}\,e\cdot\mathrm{cm}$` target budget:** Achieving $\le 10\%$ lattice uncertainty on $|\bar\theta|$ requires total-error reductions of **`2.30×`** (`Liang2023`, mapping to $|\bar\theta|<2.03\times 10^{-12}$), **`1.79×`** (`Blum2026`, $|\bar\theta|<6.00\times 10^{-13}$), or **`4.67×`** (`Dragos2021`, $|\bar\theta|<1.97\times 10^{-12}$) — *after* eliminating continuum, FV, chiral, and excited-state systematics.

---

## Dynamic Primary-Source Audit (`data/audit_report.json`)

Strictly separated into **12 `checked_by_calculation` entries (`6` dynamically flagged, `6` unflagged, zero hardcoded booleans)** and **18 `manual_reading_only` PDFs** (with 5 key pages visually inspected as PNGs):

- **Flagged `AUD-01`:** `arXiv:2411.15198v1` Table 1 (p. 7 PNG) prints `0.1995 fm` instead of `0.1095(25) fm` (Dragos 2021 A1 spacing; digit transposition).
- **Flagged `AUD-02`:** `arXiv:2411.15198v1` Table 1 (p. 7 PNG) prints `0.0114 fm` instead of `0.1105(3) fm` (Liang 2023 24I spacing; `~10×` decimal shift).
- **Flagged `AUD-03`:** Card source 1 (`2411.15198v1` Table 1) quotes Bhattacharya 2021 **without $N\pi$** (`-0.003(7)(20)`), while card source 2 (`2607.10606v1` Table IV, p. 36 PNG) quotes Bhattacharya 2021 **with $N\pi$** (`-28(18)(54)×10^-3`) without labeling it (9.33× central-value gap; both compatible with zero within errors).
- **Flagged `AUD-08`:** `2607.10606v1` Eq. (79) matches `m_π± = 139.57 MeV` (`-0.005016`, `AUD-07` unflagged `0.32%`), whereas `m_π0 = 134.98 MeV` gives `-0.004788` (`4.25%` below `-0.0050`).
- **Flagged `AUD-11`:** Two-sided 90% Gaussian quantile `1.64485 × sqrt(1.1^2 + 0.2^2)e-26 = 1.839e-26 e cm` (`+2.17%` vs Abel 2020 Feldman–Cousins `1.8e-26 e cm`).
- **Flagged `AUD-12`:** Shared RBC/UKQCD `24I-010` ensemble labeled `420 MeV` (`N_cfg=1100`) in `2607.10606v1` vs `432 MeV` (`N_cfg=508`) in `2301.04331` (`2.86%`; `24I-020`: `576` vs `560 MeV`).
- **Unflagged (`6`):** `AUD-04` (`E_0 = 0.03910` vs `0.039 GeV^2`), `AUD-05` (`|D_01| = 0.4564` vs `0.46 fm`), `AUD-06` (`|E_0 D_01| = 0.0904` vs `0.089 GeV`, `1.62%`), `AUD-07` (`d_n(139.57) = -0.005016` vs `-0.0050`), `AUD-09` (Eq. (80) quadrature `0.000806` vs `0.0008`), and **`AUD-10` (withdrawn as a discrepancy in round-1 review:** Eq. (47) writes $\frac{g^2}{32\pi^2}\epsilon_{\mu\nu\alpha\beta}\mathrm{Tr}[G_{\mu\nu}G_{\alpha\beta}]$ and Eq. (51) writes $\frac{1}{16\pi^2}\mathrm{Tr}[G_{\mu\nu}\tilde G_{\mu\nu}]$ with $\tilde G_{\mu\nu}=\frac{1}{2}\epsilon_{\mu\nu\alpha\beta}G_{\alpha\beta}$ and $g$ absorbed into $G$, giving exact normalization ratio `1.00000000000`; Eq. (48) writes $\frac{g^2}{16\pi^2}\epsilon\mathrm{Tr}[GG] = 2\rho_Q$, consistent with Eq. (47)).

## Sources

All 18 PDFs listed in `data/audit_report.json` (`manual_reading_only`, including `arXiv:hep-lat/0504005v1` added in round-1 review) were downloaded privately outside this repository and inspected directly; none are redistributed here.

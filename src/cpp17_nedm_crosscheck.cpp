// Independent zero-dependency ISO C++17 cross-check for PC-2359 (Theorems T1-T5).
// Compiled with: g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

namespace {
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kHbarc = 0.1973269804;
constexpr double kMp = 0.93827208816;
constexpr double kMn = 0.93956542052;
constexpr double kMnavg = 0.93891875434;
constexpr double kMpi0 = 0.1349768;
constexpr double kMpipm = 0.13957039;
constexpr double kFpi = 0.0922;
constexpr double kGa = 1.2754;
constexpr double kAlphaEmInv = 137.035999177;
constexpr double kRe2n = -0.1155;

double k0_integral(double z) {
  // High-accuracy composite trapezoid rule on K_0(z) = int_0^inf exp(-z cosh t) dt
  // Exponential convergence for smooth decaying even integrand!
  const int N = 400;
  const double tmax = 7.0;  // exp(-z * cosh(7)) << 1e-300 for z >= 1
  const double h = tmax / static_cast<double>(N);
  double sum = 0.5 * std::exp(-z);
  for (int i = 1; i < N; ++i) {
    const double t = static_cast<double>(i) * h;
    sum += std::exp(-z * std::cosh(t));
  }
  return h * sum;
}

double lattice_k0_sum(double z, int nmax) {
  double s = 0.0;
  for (int nx = -nmax; nx <= nmax; ++nx) {
    for (int ny = -nmax; ny <= nmax; ++ny) {
      for (int nz = -nmax; nz <= nmax; ++nz) {
        const int r2 = nx * nx + ny * ny + nz * nz;
        if (r2 > 0 && r2 <= nmax * nmax) {
          const double arg = z * std::sqrt(static_cast<double>(r2));
          if (arg <= 100.0) {
            s += k0_integral(arg);
          }
        }
      }
    }
  }
  return s;
}

std::array<double, 4> ols_weights(double h) {
  const std::array<double, 4> l{4.0, 6.0, 8.0, 10.0};
  std::array<double, 4> u{};
  double su = 0.0;
  double ss = 0.0;
  for (int j = 0; j < 4; ++j) {
    u[j] = std::exp(-h * l[j]);
    su += u[j];
    ss += u[j] * u[j];
  }
  const double den = 4.0 * ss - su * su;
  std::array<double, 4> c{};
  for (int j = 0; j < 4; ++j) {
    c[j] = (ss - su * u[j]) / den;
  }
  return c;
}

// Invert 4x4 SPD matrix via Gauss-Jordan (tiny fixed size, full pivoting not needed for SPD)
std::array<std::array<double, 4>, 4> inv4(std::array<std::array<double, 4>, 4> a) {
  std::array<std::array<double, 4>, 4> inv{};
  for (int i = 0; i < 4; ++i) inv[i][i] = 1.0;
  for (int col = 0; col < 4; ++col) {
    int piv = col;
    for (int r = col + 1; r < 4; ++r) {
      if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
    }
    if (piv != col) {
      std::swap(a[col], a[piv]);
      std::swap(inv[col], inv[piv]);
    }
    const double d = a[col][col];
    for (int c = 0; c < 4; ++c) {
      a[col][c] /= d;
      inv[col][c] /= d;
    }
    for (int r = 0; r < 4; ++r) {
      if (r == col) continue;
      const double f = a[r][col];
      for (int c = 0; c < 4; ++c) {
        a[r][c] -= f * a[col][c];
        inv[r][c] -= f * inv[col][c];
      }
    }
  }
  return inv;
}

std::array<double, 4> gls_weights(double h, double rho) {
  const std::array<double, 4> l{4.0, 6.0, 8.0, 10.0};
  std::array<double, 4> w{};
  for (int i = 0; i < 4; ++i) w[i] = std::exp(0.24 * (l[i] - 4.0));
  std::array<std::array<double, 4>, 4> C{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      C[i][j] = (i == j ? 1.0 : rho) * w[i] * w[j];
    }
  }
  const auto Ci = inv4(C);
  std::array<std::array<double, 2>, 4> A{};
  for (int i = 0; i < 4; ++i) {
    A[i][0] = 1.0;
    A[i][1] = std::exp(-h * l[i]);
  }
  std::array<std::array<double, 2>, 4> CiA{};
  for (int i = 0; i < 4; ++i) {
    for (int k = 0; k < 2; ++k) {
      double s = 0.0;
      for (int j = 0; j < 4; ++j) s += Ci[i][j] * A[j][k];
      CiA[i][k] = s;
    }
  }
  double m00 = 0.0, m01 = 0.0, m11 = 0.0;
  for (int i = 0; i < 4; ++i) {
    m00 += A[i][0] * CiA[i][0];
    m01 += A[i][0] * CiA[i][1];
    m11 += A[i][1] * CiA[i][1];
  }
  const double det = m00 * m11 - m01 * m01;
  const double v0 = m11 / det;
  const double v1 = -m01 / det;
  std::array<double, 4> c{};
  for (int i = 0; i < 4; ++i) c[i] = CiA[i][0] * v0 + CiA[i][1] * v1;
  return c;
}

double quad_form(const std::array<double, 4>& c, double sigma, double rho) {
  const std::array<double, 4> l{4.0, 6.0, 8.0, 10.0};
  std::array<double, 4> w{};
  for (int i = 0; i < 4; ++i) w[i] = sigma * std::exp(0.24 * (l[i] - 4.0));
  double s = 0.0;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      s += c[i] * ((i == j ? 1.0 : rho) * w[i] * w[j]) * c[j];
    }
  }
  return s;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: cpp17_nedm_crosscheck <out.json>\n";
    return 1;
  }

  // T1: SO(2) rotation, proton leakage, neutron Q^2 slope leakage
  const double alpha = 0.137;
  const double f2 = -1.91304273;
  const double f3 = 0.0028;
  const double f2t = f2 * std::cos(2.0 * alpha) + f3 * std::sin(2.0 * alpha);
  const double f3t = -f2 * std::sin(2.0 * alpha) + f3 * std::cos(2.0 * alpha);
  const double t1_so2_err = std::fabs((f2t * f2t + f3t * f3t) - (f2 * f2 + f3 * f3));
  const double dp_per_da1 = kHbarc / (2.0 * kMp);
  const double dn_slope_per_da1 = kRe2n / (12.0 * kMn * kHbarc);

  // T2: 24I non-Hermitian GEVP, polarizability, Richardson extrapolation on 2607 Table III
  const double e0_gev2 = (6.0 * kPi / (24.0 * 64.0)) * 1.785 * 1.785;
  const double e_ch = std::sqrt(4.0 * kPi / kAlphaEmInv);
  const double d01_fm = std::sqrt(2.0 * kPi * 1.2e-3 * (0.5 / kHbarc) / (e_ch * e_ch));
  const double aE1 = e0_gev2 * (d01_fm / kHbarc);
  const double ep1 = 2.0 * aE1 / 0.5;
  const double ep2 = 4.0 * aE1 / 0.5;
  const double two_level_shift = (std::sqrt(1.0 - ep1 * ep1) / std::sqrt(1.0 - ep2 * ep2)) - 1.0;
  // Exact 2x2 non-Hermitian complex eigenvalue check:
  const double de = 0.5;
  const std::complex<double> off(aE1, 0.01);
  const std::complex<double> lam0 = -std::sqrt(std::complex<double>(de * de / 4.0, 0.0) - off * off);
  const std::complex<double> det_chk = (std::complex<double>(-de / 2.0, 0.0) - lam0) *
                                         (std::complex<double>(de / 2.0, 0.0) - lam0) + off * off;
  const double t2_det_err = std::abs(det_chk);
  const double rich_24I005 = (4.0 * (-0.0128) - (-0.0115)) / 3.0;
  const double rich_24I010 = (4.0 * (-0.0152) - (-0.0141)) / 3.0;
  const double rich_24I020 = (4.0 * (-0.0109) - (-0.0122)) / 3.0;

  // T3: Exact WLS for 2607 Table III |nz|=1 stat, plus 3D K_0 FV sum at m_pi*L = 4.0
  const std::array<double, 3> m_vals{0.576, 0.420, 0.340};
  const std::array<double, 3> y1{-0.0109, -0.0152, -0.0128};
  const std::array<double, 3> s1{0.0011, 0.0010, 0.0012};
  double g00 = 0.0, g01 = 0.0, g11 = 0.0, r0 = 0.0, r1 = 0.0;
  for (int i = 0; i < 3; ++i) {
    const double x1 = m_vals[i] * m_vals[i];
    const double x2 = x1 * std::log(x1 / (kMnavg * kMnavg));
    const double w = 1.0 / (s1[i] * s1[i]);
    g00 += w * x1 * x1;
    g01 += w * x1 * x2;
    g11 += w * x2 * x2;
    r0 += w * x1 * y1[i];
    r1 += w * x2 * y1[i];
  }
  const double det3 = g00 * g11 - g01 * g01;
  const double c0 = (g11 * r0 - g01 * r1) / det3;
  const double c1 = (-g01 * r0 + g00 * r1) / det3;
  const double dn135 = c0 * kMpi0 * kMpi0 + c1 * kMpi0 * kMpi0 * std::log(kMpi0 * kMpi0 / (kMnavg * kMnavg));
  const double dn139 = c0 * kMpipm * kMpipm + c1 * kMpipm * kMpipm * std::log(kMpipm * kMpipm / (kMnavg * kMnavg));
  const double c1_lo = -kGa * (-17.2e-3) * kHbarc / (8.0 * kPi * kPi * kFpi * kMpi0 * kMpi0);
  const double sk0_4 = lattice_k0_sum(4.0, 10);

  // T4: Illustrative reflection-positive negative-tail variance-bound check (T=64) & Gaussian truncation at c=2
  // (Positive-AR(1) gluonic ratio withdrawn in round-1 review per arXiv:hep-lat/0504005v1.)
  const double toy_eps = 0.05;
  const double toy_r = std::exp(-0.923 * 0.1105 / kHbarc);
  auto toy_c = [&](int tau) -> double { return tau == 0 ? 1.0 : -toy_eps * std::pow(toy_r, tau); };
  double toy_double = 0.0;
  for (int i = 0; i < 64; ++i) {
    for (int j = 0; j < 64; ++j) {
      toy_double += toy_c(std::abs(i - j));
    }
  }
  double toy_closed = 64.0 * toy_c(0);
  for (int tau = 1; tau < 64; ++tau) {
    toy_closed += 2.0 * static_cast<double>(64 - tau) * toy_c(tau);
  }
  const double t4_rp_id_err = std::fabs(toy_double - toy_closed);
  const double t4_rp_toy_neg_ratio = toy_closed;
  const double c_tr = 2.0;
  const double phi2 = std::exp(-0.5 * c_tr * c_tr) / std::sqrt(2.0 * kPi);
  const double prob2 = std::erf(c_tr / std::sqrt(2.0));
  const double t4_trunc_bias2 = -2.0 * c_tr * phi2 / prob2;

  // T5: Exact benchmark row OLS/GLS analytics + deterministic 200,000-sample MC replay
  const double d_b = 0.22, h_b = 0.25, sc_b = 0.15, off_b = 0.0025, x_b = 1.0, a_b = 0.05, b_b = -0.015, sig_b = 0.006, rho_b = 0.36;
  const std::array<double, 4> lgrid{4.0, 6.0, 8.0, 10.0};
  std::array<double, 4> v_b{}, w_b{};
  for (int j = 0; j < 4; ++j) {
    v_b[j] = sc_b * x_b + off_b + a_b * std::exp(-d_b * lgrid[j]) + b_b * std::exp(-2.4 * d_b * lgrid[j]);
    w_b[j] = sig_b * std::exp(0.24 * (lgrid[j] - 4.0));
  }
  const auto co = ols_weights(h_b);
  const auto cg = gls_weights(h_b, rho_b);
  double ols_mean = 0.0, gls_mean = 0.0;
  for (int j = 0; j < 4; ++j) {
    ols_mean += co[j] * v_b[j] / sc_b;
    gls_mean += cg[j] * v_b[j] / sc_b;
  }
  const double plat_bias = v_b[3] / sc_b - x_b;
  const double ols_bias = ols_mean - x_b;
  const double gls_bias = gls_mean - x_b;
  const double plat_rmse = std::sqrt(plat_bias * plat_bias + quad_form({0, 0, 0, 1}, sig_b, rho_b) / (sc_b * sc_b));
  const double ols_rmse = std::sqrt(ols_bias * ols_bias + quad_form(co, sig_b, rho_b) / (sc_b * sc_b));
  const double gls_rmse = std::sqrt(gls_bias * gls_bias + quad_form(cg, sig_b, rho_b) / (sc_b * sc_b));

  // Deterministic 200,000-sample MC replay (exact solve.cpp correlation structure 0.6*z + 0.8*g)
  std::mt19937_64 rng(23592026ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  const int R = 200000;
  double sp2 = 0.0, so2 = 0.0, sg2 = 0.0;
  for (int k = 0; k < R; ++k) {
    const double z = nd(rng);
    double yo = 0.0, yg = 0.0, yl = 0.0;
    for (int j = 0; j < 4; ++j) {
      yl = (v_b[j] + w_b[j] * (0.6 * z + 0.8 * nd(rng))) / sc_b;
      yo += co[j] * yl;
      yg += cg[j] * yl;
    }
    sp2 += (yl - x_b) * (yl - x_b);
    so2 += (yo - x_b) * (yo - x_b);
    sg2 += (yg - x_b) * (yg - x_b);
  }
  const double mc_plat_rmse = std::sqrt(sp2 / static_cast<double>(R));
  const double mc_ols_rmse = std::sqrt(so2 / static_cast<double>(R));
  const double mc_gls_rmse = std::sqrt(sg2 / static_cast<double>(R));

  std::ofstream out(argv[1]);
  if (!out) {
    std::cerr << "failed to open output file\n";
    return 1;
  }
  out << std::setprecision(15) << std::scientific;
  out << "{\n"
      << "  \"t1_so2_norm_err\": " << t1_so2_err << ",\n"
      << "  \"t1_dp_per_da1_fm\": " << dp_per_da1 << ",\n"
      << "  \"t1_dn_slope_per_da1\": " << dn_slope_per_da1 << ",\n"
      << "  \"t2_e0_gev2\": " << e0_gev2 << ",\n"
      << "  \"t2_d01_fm\": " << d01_fm << ",\n"
      << "  \"t2_det_err\": " << t2_det_err << ",\n"
      << "  \"t2_two_level_rel_shift_2_vs_1\": " << two_level_shift << ",\n"
      << "  \"t2_rich_24I005\": " << rich_24I005 << ",\n"
      << "  \"t2_rich_24I010\": " << rich_24I010 << ",\n"
      << "  \"t2_rich_24I020\": " << rich_24I020 << ",\n"
      << "  \"t3_c0_nz1_stat\": " << c0 << ",\n"
      << "  \"t3_c1_nz1_stat\": " << c1 << ",\n"
      << "  \"t3_c1_lo_135\": " << c1_lo << ",\n"
      << "  \"t3_dn_135_nz1_stat\": " << dn135 << ",\n"
      << "  \"t3_dn_139p6_nz1_stat\": " << dn139 << ",\n"
      << "  \"t3_sum_k0_z4\": " << sk0_4 << ",\n"
      << "  \"t4_rp_identity_err\": " << t4_rp_id_err << ",\n"
      << "  \"t4_rp_toy_neg_ratio\": " << t4_rp_toy_neg_ratio << ",\n"
      << "  \"t4_trunc_bias_c2\": " << t4_trunc_bias2 << ",\n"
      << "  \"t5_analytic_plat_rmse\": " << plat_rmse << ",\n"
      << "  \"t5_analytic_ols_rmse\": " << ols_rmse << ",\n"
      << "  \"t5_analytic_gls_rmse\": " << gls_rmse << ",\n"
      << "  \"t5_mc_plat_rmse\": " << mc_plat_rmse << ",\n"
      << "  \"t5_mc_ols_rmse\": " << mc_ols_rmse << ",\n"
      << "  \"t5_mc_gls_rmse\": " << mc_gls_rmse << "\n"
      << "}\n";
  return 0;
}

"""Physics and risk formulas from Ferrara et al. (2025), arXiv:2508.05876.
Equation numbers refer to that paper. Geometry in km unless a name ends with _m."""
import numpy as np

MU = 3.986e5          # km^3/s^2
R_EARTH = 6371.0      # km
G0 = 9.80665          # m/s^2


def bplane_cov(rel_pos, rel_vel, sig_t, sig_c):
    """Eq (4)-(6): combined position covariance projected on the conjunction (B) plane.
    Diagonal covariances built from the position sigmas (RTN). Returns a 2x2 matrix."""
    rel_pos, rel_vel = np.asarray(rel_pos, float), np.asarray(rel_vel, float)
    cov = np.diag(np.asarray(sig_t, float) ** 2 + np.asarray(sig_c, float) ** 2)
    x = rel_pos / np.linalg.norm(rel_pos)
    y = np.cross(rel_pos, rel_vel)
    y = y / np.linalg.norm(y)
    T = np.vstack([x, y])
    return T @ cov @ T.T


def poc_approx(d_m, sigma_b, r_hb):
    """Eq (8): approximate probability of collision, with rho_B = [d_m, 0]. Same length unit for all inputs."""
    det = np.linalg.det(sigma_b)
    expo = -0.5 * sigma_b[1, 1] * d_m ** 2 / det
    return r_hb ** 2 / (2.0 * np.sqrt(det)) * np.exp(expo)


def safe_miss_distance(sigma_b, r_hb, p_target):
    """Eq (11) with P_C/lambda = p_target. Returns 0.0 if a zero miss distance is already safe."""
    det = np.linalg.det(sigma_b)
    arg = 2.0 * np.sqrt(det) * p_target / r_hb ** 2
    if arg >= 1.0:
        return 0.0
    return float(np.sqrt(-(2.0 * det / sigma_b[1, 1]) * np.log(arg)))


def phase_shift(rho_t, d_m, d_new, r_s):
    """Eq (9): phase shift (rad) raising the miss distance from d_m to d_new. Lengths in km.
    Uses |rho_t| (assumption: the paper requires rho_t > 0)."""
    rho_t = abs(rho_t)
    return (-rho_t + np.sqrt(rho_t ** 2 - (d_m ** 2 - d_new ** 2))) / r_s


def circular_orbit(alt_km):
    r_s = R_EARTH + alt_km
    return r_s, np.sqrt(MU / r_s), 2.0 * np.pi * np.sqrt(r_s ** 3 / MU)


def transit_orbit(dtheta, n_r, r_s, v_s, t_s):
    """Eq (15) with equality, (14), (16). Returns transit period, radius, speed, delta-v (km/s)."""
    t_t = t_s + r_s * dtheta / (n_r * v_s)
    r_t = (MU * t_t ** 2 / (4.0 * np.pi ** 2)) ** (1.0 / 3.0)
    v_t = np.sqrt(MU / r_t)
    return t_t, r_t, v_t, abs(2.0 * (v_s - v_t))


def propellant_mass(dv_kms, m0_kg, isp_s):
    """Eq (17): Tsiolkovsky equation."""
    return m0_kg * (1.0 - np.exp(-dv_kms * 1000.0 / (isp_s * G0)))


def maneuver_fuel(t_days, d_m_m, rho_t_m, sigma_b_m, r_hb_m, alt_km, p_target=1e-6, lam=10.0,
                  m0_kg=300.0, isp_s=300.0):
    """Propellant (kg) to maneuver t_days before closest approach, sizing the maneuver from the CDM.
    Inputs in metres. The maneuver must lower the current approximate PoC to min(p_target, p_now / lam).
    Done in log space (Eq 13 solved for the distance), so even PoC values far below the float range
    give a well-defined, strictly positive extra distance: a maneuver is never free.
    n_r = whole orbits available before closest approach (our reading of the paper)."""
    r_s, v_s, t_s = circular_orbit(alt_km)
    det = np.linalg.det(sigma_b_m)
    log_pref = np.log(r_hb_m ** 2 / (2.0 * np.sqrt(det)))
    log_p_now = log_pref - 0.5 * sigma_b_m[1, 1] * d_m_m ** 2 / det
    log_target = min(np.log(p_target), log_p_now - np.log(lam))
    d_safe_m = float(np.sqrt((2.0 * det / sigma_b_m[1, 1]) * (log_pref - log_target)))
    d_safe_m = max(d_safe_m, d_m_m)
    if d_safe_m <= d_m_m:
        return dict(fuel_kg=0.0, dtheta=0.0, n_r=0, dv_kms=0.0, d_safe_m=d_safe_m, feasible=True)
    dth = phase_shift(rho_t_m / 1e3, d_m_m / 1e3, d_safe_m / 1e3, r_s)
    n_r = int(np.floor(t_days * 86400.0 / t_s))
    if n_r < 1:
        return dict(fuel_kg=np.inf, dtheta=dth, n_r=0, dv_kms=np.inf, d_safe_m=d_safe_m, feasible=False)
    _, _, _, dv = transit_orbit(dth, n_r, r_s, v_s, t_s)
    return dict(fuel_kg=float(propellant_mass(dv, m0_kg, isp_s)), dtheta=dth, n_r=n_r,
                dv_kms=dv, d_safe_m=d_safe_m, feasible=True)


def maneuver_fuel_fixed_phase(t_days, alt_km, dtheta=0.01, m0_kg=300.0, isp_s=300.0):
    """Propellant (kg) for a standard maneuver with a FIXED phase shift dtheta (rad), as in the paper's
    default setting (Table 2: dtheta = 0.01). Depends only on time left and orbit altitude, so fuel
    falls as the maneuver is made earlier (more orbits available in the transit orbit)."""
    r_s, v_s, t_s = circular_orbit(alt_km)
    n_r = int(np.floor(t_days * 86400.0 / t_s))
    if n_r < 1:
        return dict(fuel_kg=np.inf, n_r=0, dv_kms=np.inf, feasible=False)
    _, _, _, dv = transit_orbit(dtheta, n_r, r_s, v_s, t_s)
    return dict(fuel_kg=float(propellant_mass(dv, m0_kg, isp_s)), n_r=n_r, dv_kms=dv, feasible=True)

import numpy as np, pytest
from physics import *

rng = np.random.default_rng(0)

def example():
    rel_pos = np.array([300.0, 800.0, 200.0])
    rel_vel = np.array([-2000.0, 5000.0, 6000.0])
    return rel_pos, rel_vel, np.array([40, 300, 50.]), np.array([200, 4000, 300.])

def test_bplane_cov_is_symmetric_pos_def():
    s = bplane_cov(*example())
    assert np.allclose(s, s.T) and np.linalg.det(s) > 0 and s.shape == (2, 2)

def test_poc_decreases_with_miss_distance_and_grows_with_radius():
    s = bplane_cov(*example())
    assert poc_approx(100, s, 10) > poc_approx(1000, s, 10) > poc_approx(5000, s, 10)
    assert poc_approx(500, s, 20) == pytest.approx(4 * poc_approx(500, s, 10))

def test_safe_miss_distance_roundtrip():
    s = bplane_cov(*example())
    for p in [1e-4, 1e-6, 1e-8]:
        d = safe_miss_distance(s, 10.0, p)
        if d > 0:
            assert poc_approx(d, s, 10.0) == pytest.approx(p, rel=1e-6)

def test_safe_miss_distance_zero_when_already_safe():
    s = bplane_cov(*example())
    assert safe_miss_distance(s, 0.01, 0.5) == 0.0

def test_phase_shift_roundtrip():
    r_s = R_EARTH + 500
    for _ in range(50):
        rho = rng.normal(0, 1.0, 3); rho[1] = abs(rho[1]) + 0.1
        d, d_new = np.linalg.norm(rho), np.linalg.norm(rho) + rng.uniform(0.1, 3.0)
        dth = phase_shift(rho[1], d, d_new, r_s)
        assert dth >= 0
        rho1 = rho + np.array([0, r_s * dth, 0])
        assert np.linalg.norm(rho1) == pytest.approx(d_new, rel=1e-9)

def test_transit_orbit_is_higher_and_slower():
    r_s, v_s, t_s = circular_orbit(500)
    t_t, r_t, v_t, dv = transit_orbit(0.001, 10, r_s, v_s, t_s)
    assert t_t > t_s and r_t > r_s and v_t < v_s and dv > 0

def test_more_revolutions_means_less_fuel():
    r_s, v_s, t_s = circular_orbit(500)
    dvs = [transit_orbit(0.001, n, r_s, v_s, t_s)[3] for n in [1, 5, 20, 40]]
    assert all(a > b for a, b in zip(dvs, dvs[1:]))

def test_propellant_small_dv_matches_linear_approx():
    assert propellant_mass(0.001, 300, 300) == pytest.approx(300 * 1.0 / (300 * G0), rel=1e-3)
    assert propellant_mass(0.0, 300, 300) == 0.0

def test_earlier_maneuver_uses_less_fuel():
    rel_pos, rel_vel, sig_t, sig_c = example()
    s = bplane_cov(rel_pos, rel_vel, sig_t, sig_c)
    d_m = np.linalg.norm(rel_pos)
    fuels = [maneuver_fuel(t, d_m, rel_pos[1], s, 10.0, 500, p_target=1e-9)["fuel_kg"]
             for t in [5.0, 3.0, 2.0, 1.0, 0.5]]
    assert all(a < b for a, b in zip(fuels, fuels[1:])), fuels

def test_too_late_is_infeasible():
    rel_pos, rel_vel, sig_t, sig_c = example()
    s = bplane_cov(rel_pos, rel_vel, sig_t, sig_c)
    d_m = np.linalg.norm(rel_pos)
    assert not maneuver_fuel(0.02, d_m, rel_pos[1], s, 10.0, 500)["feasible"]

def test_maneuver_is_never_free_even_for_low_risk_events():
    rel_pos, rel_vel, sig_t, sig_c = example()
    s = bplane_cov(rel_pos, rel_vel, sig_t, sig_c)
    far = 8000.0
    assert poc_approx(far, s, 10.0) < 1e-12
    r = maneuver_fuel(3.0, far, rel_pos[1], s, 10.0, 500)
    assert r["feasible"] and r["fuel_kg"] > 0

def test_high_risk_event_costs_more_than_low_risk_event():
    rel_pos, rel_vel, sig_t, sig_c = example()
    s = bplane_cov(rel_pos, rel_vel, sig_t, sig_c)
    near, far = 200.0, 6000.0
    assert maneuver_fuel(3.0, near, rel_pos[1], s, 10.0, 500)["fuel_kg"] > \
           maneuver_fuel(3.0, far, rel_pos[1], s, 10.0, 500)["fuel_kg"]


def test_fixed_phase_fuel_falls_with_earlier_maneuver():
    fuels = [maneuver_fuel_fixed_phase(t, 700)["fuel_kg"] for t in [7.0, 5.0, 3.0, 2.0, 1.0, 0.5]]
    assert all(a < b for a, b in zip(fuels, fuels[1:])), fuels

def test_fixed_phase_fuel_infeasible_when_less_than_one_orbit_left():
    assert not maneuver_fuel_fixed_phase(0.02, 700)["feasible"]

def test_fixed_phase_fuel_roughly_inverse_in_revolutions():
    a, b = maneuver_fuel_fixed_phase(1.0, 700), maneuver_fuel_fixed_phase(2.0, 700)
    assert a["fuel_kg"] / b["fuel_kg"] == pytest.approx(b["n_r"] / a["n_r"], rel=0.05)


def test_extremely_low_risk_event_still_costs_fuel():
    rel_pos, rel_vel, sig_t, sig_c = example()
    s = bplane_cov(rel_pos, rel_vel, sig_t, sig_c)
    for far in [20000.0, 60000.0, 100000.0]:
        assert poc_approx(far, s, 10.0) == 0.0 or poc_approx(far, s, 10.0) < 1e-100
        r = maneuver_fuel(3.0, far, rel_pos[1], s, 10.0, 500)
        assert r["feasible"] and r["fuel_kg"] > 0 and np.isfinite(r["fuel_kg"])

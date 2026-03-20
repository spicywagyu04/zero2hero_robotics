import numpy as np
import numpy.testing as npt
import pytest

from transforms import skew, rodrigues, matrix_log, rot_x, rot_y, rot_z, is_rot_matrix

ATOL = 1e-10


# ---------------------------------------------------------------------------
# 1. skew(omega)
# ---------------------------------------------------------------------------
class TestSkew:
    def test_output_shape_and_type(self):
        S = skew(np.array([1, 2, 3], dtype=float))
        assert isinstance(S, np.ndarray)
        assert S.shape == (3, 3)

    def test_skew_symmetric(self):
        omega = np.array([0.5, -1.3, 2.7])
        S = skew(omega)
        npt.assert_allclose(S, -S.T, atol=ATOL)

    def test_zero_diagonal(self):
        omega = np.array([4.0, -2.0, 7.0])
        S = skew(omega)
        npt.assert_allclose(np.diag(S), [0, 0, 0], atol=ATOL)

    def test_zero_vector(self):
        npt.assert_allclose(skew(np.array([0, 0, 0], dtype=float)), np.zeros((3, 3)), atol=ATOL)

    def test_known_x(self):
        expected = np.array([
            [0,  0, 0],
            [0,  0, -1],
            [0,  1, 0],
        ], dtype=float)
        npt.assert_allclose(skew(np.array([1, 0, 0], dtype=float)), expected, atol=ATOL)

    def test_known_y(self):
        expected = np.array([
            [0, 0,  1],
            [0, 0,  0],
            [-1, 0, 0],
        ], dtype=float)
        npt.assert_allclose(skew(np.array([0, 1, 0], dtype=float)), expected, atol=ATOL)

    def test_known_z(self):
        expected = np.array([
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 0],
        ], dtype=float)
        npt.assert_allclose(skew(np.array([0, 0, 1], dtype=float)), expected, atol=ATOL)

    def test_linearity(self):
        omega = np.array([1.0, -2.0, 3.0])
        a = 5.0
        npt.assert_allclose(skew(a * omega), a * skew(omega), atol=ATOL)

    def test_cross_product_equivalence(self):
        omega = np.array([2.0, -1.0, 0.5])
        v = np.array([0.3, 4.0, -2.0])
        npt.assert_allclose(skew(omega) @ v, np.cross(omega, v), atol=ATOL)


# ---------------------------------------------------------------------------
# 2. rodrigues(omega, theta)
# ---------------------------------------------------------------------------
class TestRodrigues:
    def test_output_shape_and_type(self):
        R = rodrigues(np.array([0, 0, 1], dtype=float), np.radians(45))
        assert isinstance(R, np.ndarray)
        assert R.shape == (3, 3)

    @pytest.mark.parametrize("omega", [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ])
    def test_valid_so3(self, omega):
        R = rodrigues(np.array(omega, dtype=float), np.radians(37))
        assert is_rot_matrix(R) is True

    def test_theta_zero_gives_identity(self):
        omega = np.array([1, 0, 0], dtype=float)
        npt.assert_allclose(rodrigues(omega, 0), np.eye(3), atol=ATOL)

    @pytest.mark.parametrize("theta_deg", [30, 45, 90, 120, 180])
    def test_x_axis_matches_rot_x(self, theta_deg):
        theta = np.radians(theta_deg)
        npt.assert_allclose(
            rodrigues(np.array([1, 0, 0], dtype=float), theta),
            rot_x(theta),
            atol=ATOL,
        )

    @pytest.mark.parametrize("theta_deg", [30, 45, 90, 120, 180])
    def test_y_axis_matches_rot_y(self, theta_deg):
        theta = np.radians(theta_deg)
        npt.assert_allclose(
            rodrigues(np.array([0, 1, 0], dtype=float), theta),
            rot_y(theta),
            atol=ATOL,
        )

    @pytest.mark.parametrize("theta_deg", [30, 45, 90, 120, 180])
    def test_z_axis_matches_rot_z(self, theta_deg):
        theta = np.radians(theta_deg)
        npt.assert_allclose(
            rodrigues(np.array([0, 0, 1], dtype=float), theta),
            rot_z(theta),
            atol=ATOL,
        )

    @pytest.mark.parametrize("omega", [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ])
    def test_axis_is_fixed_point(self, omega):
        omega = np.array(omega, dtype=float)
        R = rodrigues(omega, np.radians(73))
        npt.assert_allclose(R @ omega, omega, atol=ATOL)

    def test_full_revolution_is_identity(self):
        omega = np.array([0, 0, 1], dtype=float)
        npt.assert_allclose(rodrigues(omega, 2 * np.pi), np.eye(3), atol=ATOL)

    def test_inverse_rotation(self):
        omega = np.array([1, 0, 0], dtype=float)
        theta = np.radians(55)
        R_fwd = rodrigues(omega, theta)
        R_inv = rodrigues(omega, -theta)
        npt.assert_allclose(R_fwd @ R_inv, np.eye(3), atol=ATOL)

    def test_known_z_90(self):
        expected = np.array([
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 1],
        ], dtype=float)
        npt.assert_allclose(
            rodrigues(np.array([0, 0, 1], dtype=float), np.pi / 2),
            expected,
            atol=ATOL,
        )

    def test_arbitrary_axis_so3(self):
        omega = np.array([1, 1, 1], dtype=float)
        omega = omega / np.linalg.norm(omega)
        R = rodrigues(omega, np.radians(60))
        assert is_rot_matrix(R) is True


# ---------------------------------------------------------------------------
# 3. matrix_log(R)
# ---------------------------------------------------------------------------
class TestMatrixLog:
    def test_identity_gives_zero_theta(self):
        omega, theta = matrix_log(np.eye(3))
        assert np.isclose(theta, 0, atol=ATOL)

    @pytest.mark.parametrize("rot_func, expected_axis", [
        (rot_x, [1, 0, 0]),
        (rot_y, [0, 1, 0]),
        (rot_z, [0, 0, 1]),
    ])
    def test_known_90_degree(self, rot_func, expected_axis):
        R = rot_func(np.pi / 2)
        omega, theta = matrix_log(R)
        npt.assert_allclose(theta, np.pi / 2, atol=ATOL)
        npt.assert_allclose(omega, expected_axis, atol=ATOL)

    @pytest.mark.parametrize("rot_func, expected_axis", [
        (rot_x, [1, 0, 0]),
        (rot_y, [0, 1, 0]),
        (rot_z, [0, 0, 1]),
    ])
    def test_known_arbitrary_angle(self, rot_func, expected_axis):
        theta_in = 0.7
        R = rot_func(theta_in)
        omega, theta = matrix_log(R)
        npt.assert_allclose(theta, theta_in, atol=ATOL)
        npt.assert_allclose(omega, expected_axis, atol=ATOL)

    @pytest.mark.parametrize("rot_func, expected_axis", [
        (rot_x, [1, 0, 0]),
        (rot_y, [0, 1, 0]),
        (rot_z, [0, 0, 1]),
    ])
    def test_180_degree_edge_case(self, rot_func, expected_axis):
        R = rot_func(np.pi)
        omega, theta = matrix_log(R)
        npt.assert_allclose(theta, np.pi, atol=ATOL)
        npt.assert_allclose(np.abs(omega), np.abs(expected_axis), atol=ATOL)

    def test_round_trip_with_rodrigues(self):
        omega_in = np.array([0, 0, 1], dtype=float)
        theta_in = np.radians(63)
        R = rodrigues(omega_in, theta_in)
        omega_out, theta_out = matrix_log(R)
        npt.assert_allclose(theta_out, theta_in, atol=ATOL)
        npt.assert_allclose(omega_out, omega_in, atol=ATOL)

    def test_round_trip_arbitrary_axis(self):
        omega_in = np.array([1, 2, 3], dtype=float)
        omega_in = omega_in / np.linalg.norm(omega_in)
        theta_in = np.radians(47)
        R = rodrigues(omega_in, theta_in)
        omega_out, theta_out = matrix_log(R)
        npt.assert_allclose(theta_out, theta_in, atol=ATOL)
        npt.assert_allclose(omega_out, omega_in, atol=ATOL)

    def test_composed_rotation_round_trip(self):
        R = rot_x(0.3) @ rot_y(0.5) @ rot_z(0.7)
        omega, theta = matrix_log(R)
        R_recovered = rodrigues(omega, theta)
        npt.assert_allclose(R_recovered, R, atol=ATOL)

    def test_omega_is_unit_vector(self):
        R = rot_z(np.radians(45))
        omega, theta = matrix_log(R)
        if theta > ATOL:
            npt.assert_allclose(np.linalg.norm(omega), 1.0, atol=ATOL)

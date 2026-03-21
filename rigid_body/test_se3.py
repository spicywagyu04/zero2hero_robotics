import numpy as np
import numpy.testing as npt
import pytest

from transforms import (
    homogeneous, adjoint, se3_exp,
    rot_x, rot_y, rot_z, skew, rodrigues, is_rot_matrix,
)

ATOL = 1e-10


# ---------------------------------------------------------------------------
# 1. homogeneous(R, p)
# ---------------------------------------------------------------------------
class TestHomogeneous:
    def test_output_shape_and_type(self):
        T = homogeneous(np.eye(3), np.array([1, 2, 3], dtype=float))
        assert isinstance(T, np.ndarray)
        assert T.shape == (4, 4)

    def test_identity(self):
        T = homogeneous(np.eye(3), np.zeros(3))
        npt.assert_allclose(T, np.eye(4), atol=ATOL)

    def test_upper_left_block_is_R(self):
        R = rot_z(np.radians(45))
        T = homogeneous(R, np.array([5, 6, 7], dtype=float))
        npt.assert_allclose(T[:3, :3], R, atol=ATOL)

    def test_upper_right_column_is_p(self):
        p = np.array([10, -3, 0.5])
        T = homogeneous(rot_x(0.3), p)
        npt.assert_allclose(T[:3, 3], p, atol=ATOL)

    @pytest.mark.parametrize("R, p", [
        (rot_x(np.radians(30)), np.array([1, 2, 3], dtype=float)),
        (rot_y(np.radians(90)), np.array([0, 0, 0], dtype=float)),
        (rot_z(np.pi), np.array([-1, -2, -3], dtype=float)),
    ])
    def test_bottom_row(self, R, p):
        T = homogeneous(R, p)
        npt.assert_allclose(T[3, :], [0, 0, 0, 1], atol=ATOL)

    def test_pure_rotation(self):
        R = rot_x(np.pi / 2)
        T = homogeneous(R, np.zeros(3))
        npt.assert_allclose(T[:3, :3], R, atol=ATOL)
        npt.assert_allclose(T[:3, 3], [0, 0, 0], atol=ATOL)

    def test_pure_translation(self):
        p = np.array([4, 5, 6], dtype=float)
        T = homogeneous(np.eye(3), p)
        npt.assert_allclose(T[:3, :3], np.eye(3), atol=ATOL)
        npt.assert_allclose(T[:3, 3], p, atol=ATOL)

    def test_known_rot_x_90_with_translation(self):
        R = rot_x(np.pi / 2)
        p = np.array([1, 2, 3], dtype=float)
        expected = np.array([
            [1, 0,  0, 1],
            [0, 0, -1, 2],
            [0, 1,  0, 3],
            [0, 0,  0, 1],
        ], dtype=float)
        T = homogeneous(R, p)
        npt.assert_allclose(T, expected, atol=ATOL)


# ---------------------------------------------------------------------------
# 2. adjoint(T)
# ---------------------------------------------------------------------------
class TestAdjoint:
    def test_output_shape_and_type(self):
        Ad = adjoint(np.eye(4))
        assert isinstance(Ad, np.ndarray)
        assert Ad.shape == (6, 6)

    def test_identity_gives_identity(self):
        Ad = adjoint(np.eye(4))
        npt.assert_allclose(Ad, np.eye(6), atol=ATOL)

    def test_upper_left_block_is_R(self):
        R = rot_z(np.radians(60))
        p = np.array([1, 2, 3], dtype=float)
        T = homogeneous(R, p)
        Ad = adjoint(T)
        npt.assert_allclose(Ad[:3, :3], R, atol=ATOL)

    def test_upper_right_block_is_zero(self):
        R = rot_x(0.7)
        p = np.array([4, 5, 6], dtype=float)
        T = homogeneous(R, p)
        Ad = adjoint(T)
        npt.assert_allclose(Ad[:3, 3:6], np.zeros((3, 3)), atol=ATOL)

    def test_lower_left_block_is_skew_p_times_R(self):
        R = rot_y(np.radians(45))
        p = np.array([1, -2, 3], dtype=float)
        T = homogeneous(R, p)
        Ad = adjoint(T)
        npt.assert_allclose(Ad[3:6, :3], skew(p) @ R, atol=ATOL)

    def test_lower_right_block_is_R(self):
        R = rot_z(1.2)
        p = np.array([7, 8, 9], dtype=float)
        T = homogeneous(R, p)
        Ad = adjoint(T)
        npt.assert_allclose(Ad[3:6, 3:6], R, atol=ATOL)

    def test_pure_rotation_block_diagonal(self):
        R = rot_x(np.radians(90))
        T = homogeneous(R, np.zeros(3))
        Ad = adjoint(T)
        expected = np.block([
            [R, np.zeros((3, 3))],
            [np.zeros((3, 3)), R],
        ])
        npt.assert_allclose(Ad, expected, atol=ATOL)

    def test_pure_translation(self):
        p = np.array([2, -1, 4], dtype=float)
        T = homogeneous(np.eye(3), p)
        Ad = adjoint(T)
        expected = np.block([
            [np.eye(3), np.zeros((3, 3))],
            [skew(p), np.eye(3)],
        ])
        npt.assert_allclose(Ad, expected, atol=ATOL)

    def test_homomorphism_property(self):
        T1 = homogeneous(rot_x(0.3), np.array([1, 2, 3], dtype=float))
        T2 = homogeneous(rot_z(0.7), np.array([-1, 0, 5], dtype=float))
        npt.assert_allclose(
            adjoint(T1 @ T2),
            adjoint(T1) @ adjoint(T2),
            atol=ATOL,
        )

    def test_adjoint_of_inverse(self):
        T = homogeneous(rot_y(0.9), np.array([3, -1, 2], dtype=float))
        npt.assert_allclose(
            adjoint(np.linalg.inv(T)),
            np.linalg.inv(adjoint(T)),
            atol=ATOL,
        )


# ---------------------------------------------------------------------------
# 3. se3_exp(twist, theta)
# ---------------------------------------------------------------------------
class TestSe3Exp:
    # --- Shape & identity ---------------------------------------------------
    def test_output_shape_and_type(self):
        twist = np.array([0, 0, 1, 0, 0, 0], dtype=float)
        T = se3_exp(twist, np.pi / 4)
        assert isinstance(T, np.ndarray)
        assert T.shape == (4, 4)

    @pytest.mark.parametrize("twist", [
        np.array([1, 0, 0, 0, 0, 0], dtype=float),
        np.array([0, 0, 0, 1, 0, 0], dtype=float),
        np.array([0, 0, 1, 1, 0, 0], dtype=float),
    ])
    def test_bottom_row(self, twist):
        T = se3_exp(twist, 1.0)
        npt.assert_allclose(T[3, :], [0, 0, 0, 1], atol=ATOL)

    def test_theta_zero_gives_identity(self):
        twist = np.array([0, 0, 1, 1, 2, 3], dtype=float)
        T = se3_exp(twist, 0.0)
        npt.assert_allclose(T, np.eye(4), atol=ATOL)

    # --- Pure translation (omega=0, ||v||=1) --------------------------------
    @pytest.mark.parametrize("v, expected_p", [
        ([1, 0, 0], [2, 0, 0]),
        ([0, 1, 0], [0, 2, 0]),
        ([0, 0, 1], [0, 0, 2]),
    ])
    def test_pure_translation_axis_aligned(self, v, expected_p):
        twist = np.array([0, 0, 0] + v, dtype=float)
        T = se3_exp(twist, 2.0)
        npt.assert_allclose(T[:3, :3], np.eye(3), atol=ATOL)
        npt.assert_allclose(T[:3, 3], expected_p, atol=ATOL)

    def test_pure_translation_arbitrary_direction(self):
        v = np.array([1, 1, 1], dtype=float)
        v = v / np.linalg.norm(v)
        twist = np.concatenate([np.zeros(3), v])
        theta = 3.5
        T = se3_exp(twist, theta)
        npt.assert_allclose(T[:3, :3], np.eye(3), atol=ATOL)
        npt.assert_allclose(T[:3, 3], v * theta, atol=ATOL)

    def test_pure_translation_rotation_block_is_identity(self):
        twist = np.array([0, 0, 0, 0, 1, 0], dtype=float)
        T = se3_exp(twist, 5.0)
        npt.assert_allclose(T[:3, :3], np.eye(3), atol=ATOL)

    # --- Pure rotation (v=0, ||omega||=1) -----------------------------------
    @pytest.mark.parametrize("omega, rot_func", [
        ([1, 0, 0], rot_x),
        ([0, 1, 0], rot_y),
        ([0, 0, 1], rot_z),
    ])
    @pytest.mark.parametrize("theta_deg", [30, 45, 90, 120, 180])
    def test_pure_rotation_matches_rodrigues(self, omega, rot_func, theta_deg):
        theta = np.radians(theta_deg)
        twist = np.array(omega + [0, 0, 0], dtype=float)
        T = se3_exp(twist, theta)
        npt.assert_allclose(T[:3, :3], rot_func(theta), atol=ATOL)

    def test_pure_rotation_translation_block_is_zero(self):
        twist = np.array([0, 0, 1, 0, 0, 0], dtype=float)
        T = se3_exp(twist, np.pi / 3)
        npt.assert_allclose(T[:3, 3], [0, 0, 0], atol=ATOL)

    @pytest.mark.parametrize("omega", [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ])
    def test_pure_rotation_gives_identity_R(self, omega):
        twist = np.array(omega + [0, 0, 0], dtype=float)
        T = se3_exp(twist, np.pi / 2)
        expected = homogeneous(rodrigues(np.array(omega, dtype=float), np.pi / 2), np.zeros(3))
        npt.assert_allclose(T, expected, atol=ATOL)

    # --- General screw motion -----------------------------------------------
    def test_known_screw_z_axis(self):
        """Screw about z-axis with pitch h: twist = [0, 0, 1, 0, 0, h]."""
        h = 0.5
        theta = np.pi / 2
        omega = np.array([0, 0, 1], dtype=float)
        v = np.array([0, 0, h], dtype=float)
        twist = np.concatenate([omega, v])

        T = se3_exp(twist, theta)

        # Rotation block should be rot_z(pi/2)
        npt.assert_allclose(T[:3, :3], rot_z(theta), atol=ATOL)

        # Translation: G(theta) @ v
        K = skew(omega)
        G = np.eye(3) * theta + (1 - np.cos(theta)) * K + (theta - np.sin(theta)) * K @ K
        expected_p = G @ v
        npt.assert_allclose(T[:3, 3], expected_p, atol=ATOL)

    def test_known_screw_x_axis(self):
        """Screw about x-axis with pitch h."""
        h = 1.0
        theta = np.radians(60)
        omega = np.array([1, 0, 0], dtype=float)
        v = np.array([h, 0, 0], dtype=float)
        twist = np.concatenate([omega, v])

        T = se3_exp(twist, theta)
        npt.assert_allclose(T[:3, :3], rot_x(theta), atol=ATOL)

        K = skew(omega)
        G = np.eye(3) * theta + (1 - np.cos(theta)) * K + (theta - np.sin(theta)) * K @ K
        expected_p = G @ v
        npt.assert_allclose(T[:3, 3], expected_p, atol=ATOL)

    @pytest.mark.parametrize("omega, v, theta", [
        ([0, 0, 1], [1, 0, 0], np.pi / 4),
        ([1, 0, 0], [0, 1, 0], np.pi / 3),
        ([0, 1, 0], [0, 0, 2], 1.0),
    ])
    def test_rotation_block_matches_rodrigues(self, omega, v, theta):
        twist = np.array(omega + v, dtype=float)
        T = se3_exp(twist, theta)
        npt.assert_allclose(
            T[:3, :3],
            rodrigues(np.array(omega, dtype=float), theta),
            atol=ATOL,
        )

    @pytest.mark.parametrize("omega, v, theta", [
        ([0, 0, 1], [1, 0, 0.5], np.pi / 2),
        ([1, 0, 0], [0, 2, 0], 0.8),
        ([0, 1, 0], [1, 0, 1], 1.5),
    ])
    def test_rotation_block_is_valid_so3(self, omega, v, theta):
        twist = np.array(omega + v, dtype=float)
        T = se3_exp(twist, theta)
        assert is_rot_matrix(T[:3, :3]) is True

    # --- SE(3) group properties ---------------------------------------------
    @pytest.mark.parametrize("twist, theta", [
        (np.array([0, 0, 1, 0, 0, 0], dtype=float), np.pi / 3),
        (np.array([1, 0, 0, 0, 0, 0], dtype=float), 1.2),
        (np.array([0, 0, 0, 1, 0, 0], dtype=float), 2.5),
        (np.array([0, 0, 1, 1, 0, 0.5], dtype=float), 0.7),
    ])
    def test_determinant_is_one(self, twist, theta):
        T = se3_exp(twist, theta)
        assert np.isclose(np.linalg.det(T), 1.0, atol=ATOL)

    @pytest.mark.parametrize("omega", [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ])
    def test_inverse_via_negative_theta_pure_rotation(self, omega):
        twist = np.array(omega + [0, 0, 0], dtype=float)
        theta = 0.8
        T_fwd = se3_exp(twist, theta)
        T_inv = se3_exp(twist, -theta)
        npt.assert_allclose(T_fwd @ T_inv, np.eye(4), atol=ATOL)

    def test_composition_additive_theta_pure_rotation(self):
        twist = np.array([0, 0, 1, 0, 0, 0], dtype=float)
        t1, t2 = 0.3, 0.5
        T1 = se3_exp(twist, t1)
        T2 = se3_exp(twist, t2)
        T12 = se3_exp(twist, t1 + t2)
        npt.assert_allclose(T1 @ T2, T12, atol=ATOL)

    def test_composition_additive_theta_pure_translation(self):
        twist = np.array([0, 0, 0, 0, 1, 0], dtype=float)
        t1, t2 = 1.0, 2.5
        T1 = se3_exp(twist, t1)
        T2 = se3_exp(twist, t2)
        T12 = se3_exp(twist, t1 + t2)
        npt.assert_allclose(T1 @ T2, T12, atol=ATOL)

    def test_full_revolution_pure_rotation(self):
        twist = np.array([0, 0, 1, 0, 0, 0], dtype=float)
        T = se3_exp(twist, 2 * np.pi)
        npt.assert_allclose(T, np.eye(4), atol=ATOL)

    def test_inverse_structure(self):
        twist = np.array([0, 0, 1, 1, 0, 0], dtype=float)
        T = se3_exp(twist, np.pi / 4)
        T_inv = np.linalg.inv(T)
        R = T[:3, :3]
        p = T[:3, 3]
        npt.assert_allclose(T_inv[:3, :3], R.T, atol=ATOL)
        npt.assert_allclose(T_inv[:3, 3], -R.T @ p, atol=ATOL)

    # --- Edge cases ---------------------------------------------------------
    def test_small_theta(self):
        twist = np.array([0, 0, 1, 1, 0, 0], dtype=float)
        T = se3_exp(twist, 1e-12)
        npt.assert_allclose(T, np.eye(4), atol=1e-8)

    def test_theta_pi(self):
        twist = np.array([0, 0, 1, 1, 0, 0], dtype=float)
        T = se3_exp(twist, np.pi)
        assert is_rot_matrix(T[:3, :3]) is True
        assert np.isclose(np.linalg.det(T), 1.0, atol=ATOL)

    def test_negative_theta(self):
        twist = np.array([0, 0, 0, 1, 0, 0], dtype=float)
        T = se3_exp(twist, -3.0)
        npt.assert_allclose(T[:3, 3], [-3, 0, 0], atol=ATOL)
        npt.assert_allclose(T[:3, :3], np.eye(3), atol=ATOL)

    # --- Round-trip ----------------------------------------------------------
    def test_matches_homogeneous_assembly(self):
        """Independently compute R and p, verify se3_exp matches homogeneous(R, p)."""
        omega = np.array([0, 0, 1], dtype=float)
        v = np.array([1, 0, 0.5], dtype=float)
        theta = np.pi / 3

        R = rodrigues(omega, theta)
        K = skew(omega)
        G = np.eye(3) * theta + (1 - np.cos(theta)) * K + (theta - np.sin(theta)) * K @ K
        p = G @ v

        expected = homogeneous(R, p)
        twist = np.concatenate([omega, v])
        T = se3_exp(twist, theta)
        npt.assert_allclose(T, expected, atol=ATOL)

    def test_se3_exp_with_adjoint_consistency(self):
        """Adjoint of an se3_exp result should have correct structure."""
        twist = np.array([0, 0, 1, 1, 0, 0], dtype=float)
        T = se3_exp(twist, 0.5)
        Ad = adjoint(T)
        R = T[:3, :3]
        p = T[:3, 3]
        npt.assert_allclose(Ad[:3, :3], R, atol=ATOL)
        npt.assert_allclose(Ad[:3, 3:6], np.zeros((3, 3)), atol=ATOL)
        npt.assert_allclose(Ad[3:6, :3], skew(p) @ R, atol=ATOL)
        npt.assert_allclose(Ad[3:6, 3:6], R, atol=ATOL)

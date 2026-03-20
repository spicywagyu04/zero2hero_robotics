import numpy as np
import numpy.testing as npt
import pytest

from transforms import rot_x, rot_y, rot_z, is_rot_matrix

ATOL = 1e-10


# ---------------------------------------------------------------------------
# 1. Output shape & type
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rot_func", [rot_x, rot_y, rot_z])
@pytest.mark.parametrize("angle_deg", [0, 90, 180, 270])
def test_rotation_output_shape_and_type(rot_func, angle_deg):
    R = rot_func(np.radians(angle_deg))
    assert isinstance(R, np.ndarray)
    assert R.shape == (3, 3)


# ---------------------------------------------------------------------------
# 2. Identity at theta = 0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rot_func", [rot_x, rot_y, rot_z])
def test_identity_at_zero(rot_func):
    npt.assert_allclose(rot_func(0), np.eye(3), atol=ATOL)


# ---------------------------------------------------------------------------
# 3. Known rotation matrices
# ---------------------------------------------------------------------------
class TestKnownRotationMatrices:
    def test_rot_x_90(self):
        expected = np.array([
            [1,  0,  0],
            [0,  0, -1],
            [0,  1,  0],
        ], dtype=float)
        print("ACTUAL RESULT =", rot_x(np.radians(90)))
        npt.assert_allclose(rot_x(np.radians(90)), expected, atol=ATOL)

    def test_rot_y_90(self):
        expected = np.array([
            [ 0, 0, 1],
            [ 0, 1, 0],
            [-1, 0, 0],
        ], dtype=float)
        npt.assert_allclose(rot_y(np.radians(90)), expected, atol=ATOL)

    def test_rot_z_90(self):
        expected = np.array([
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 1],
        ], dtype=float)
        npt.assert_allclose(rot_z(np.radians(90)), expected, atol=ATOL)

    def test_rot_x_180(self):
        expected = np.diag([1.0, -1.0, -1.0])
        npt.assert_allclose(rot_x(np.radians(180)), expected, atol=ATOL)

    def test_rot_y_180(self):
        expected = np.diag([-1.0, 1.0, -1.0])
        npt.assert_allclose(rot_y(np.radians(180)), expected, atol=ATOL)

    def test_rot_z_180(self):
        expected = np.diag([-1.0, -1.0, 1.0])
        npt.assert_allclose(rot_z(np.radians(180)), expected, atol=ATOL)

    @pytest.mark.parametrize("rot_func", [rot_x, rot_y, rot_z])
    def test_rot_270_equals_neg90(self, rot_func):
        npt.assert_allclose(
            rot_func(np.radians(270)),
            rot_func(np.radians(-90)),
            atol=ATOL,
        )


# ---------------------------------------------------------------------------
# 4. Vector transformations
# ---------------------------------------------------------------------------
class TestVectorTransformations:
    def test_rot_z_90_on_x_axis(self):
        v = np.array([1, 0, 0], dtype=float)
        npt.assert_allclose(rot_z(np.radians(90)) @ v, [0, 1, 0], atol=ATOL)

    def test_rot_z_90_on_y_axis(self):
        v = np.array([0, 1, 0], dtype=float)
        npt.assert_allclose(rot_z(np.radians(90)) @ v, [-1, 0, 0], atol=ATOL)

    def test_rot_x_90_on_y_axis(self):
        v = np.array([0, 1, 0], dtype=float)
        npt.assert_allclose(rot_x(np.radians(90)) @ v, [0, 0, 1], atol=ATOL)

    def test_rot_x_90_on_z_axis(self):
        v = np.array([0, 0, 1], dtype=float)
        npt.assert_allclose(rot_x(np.radians(90)) @ v, [0, -1, 0], atol=ATOL)

    def test_rot_y_90_on_x_axis(self):
        v = np.array([1, 0, 0], dtype=float)
        npt.assert_allclose(rot_y(np.radians(90)) @ v, [0, 0, -1], atol=ATOL)

    def test_rot_y_90_on_z_axis(self):
        v = np.array([0, 0, 1], dtype=float)
        npt.assert_allclose(rot_y(np.radians(90)) @ v, [1, 0, 0], atol=ATOL)

    @pytest.mark.parametrize("rot_func, axis_vector", [
        (rot_x, [1, 0, 0]),
        (rot_y, [0, 1, 0]),
        (rot_z, [0, 0, 1]),
    ])
    def test_rotation_around_own_axis_unchanged(self, rot_func, axis_vector):
        v = np.array(axis_vector, dtype=float)
        R = rot_func(np.radians(90))
        npt.assert_allclose(R @ v, v, atol=ATOL)


# ---------------------------------------------------------------------------
# 5. SO(3) properties: det = 1 and R^T R = I
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rot_func", [rot_x, rot_y, rot_z])
@pytest.mark.parametrize("angle_deg", [0, 30, 45, 60, 90, 120, 180, 270, 359.9])
def test_rotation_so3_properties(rot_func, angle_deg):
    R = rot_func(np.radians(angle_deg))
    npt.assert_allclose(np.linalg.det(R), 1.0, atol=ATOL)
    npt.assert_allclose(R.T @ R, np.eye(3), atol=ATOL)


# ---------------------------------------------------------------------------
# 6. is_rot_matrix — valid inputs
# ---------------------------------------------------------------------------
class TestIsRotMatrixValid:
    def test_identity(self):
        assert is_rot_matrix(np.eye(3)) is True

    def test_rot_x_90(self):
        assert is_rot_matrix(rot_x(np.radians(90))) is True

    def test_rot_y_45(self):
        assert is_rot_matrix(rot_y(np.radians(45))) is True

    def test_rot_z_180(self):
        assert is_rot_matrix(rot_z(np.radians(180))) is True

    def test_composed_rotation(self):
        R = rot_x(0.5) @ rot_y(1.2) @ rot_z(0.3)
        assert is_rot_matrix(R) is True


# ---------------------------------------------------------------------------
# 7. is_rot_matrix — invalid inputs
# ---------------------------------------------------------------------------
class TestIsRotMatrixInvalid:
    def test_zero_matrix(self):
        assert is_rot_matrix(np.zeros((3, 3))) is False

    def test_singular_matrix(self):
        M = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
        assert is_rot_matrix(M) is False

    def test_scaled_identity(self):
        assert is_rot_matrix(2 * np.eye(3)) is False

    def test_reflection_matrix(self):
        assert is_rot_matrix(np.diag([1.0, 1.0, -1.0])) is False

    def test_negative_determinant(self):
        assert is_rot_matrix(np.diag([-1.0, -1.0, -1.0])) is False

    def test_non_orthogonal(self):
        M = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        assert is_rot_matrix(M) is False

    def test_wrong_size_2x2(self):
        assert is_rot_matrix(np.eye(2)) is False

    def test_wrong_size_4x4(self):
        assert is_rot_matrix(np.eye(4)) is False

    def test_non_square(self):
        assert is_rot_matrix(np.ones((3, 4))) is False

    def test_random_matrix(self):
        rng = np.random.default_rng(42)
        M = rng.random((3, 3))
        assert is_rot_matrix(M) is False


# ---------------------------------------------------------------------------
# 8. Composition properties
# ---------------------------------------------------------------------------
class TestCompositions:
    def test_rotation_times_transpose_is_identity(self):
        R = rot_x(np.radians(37))
        npt.assert_allclose(R @ R.T, np.eye(3), atol=ATOL)

    def test_double_90_equals_180(self):
        R90 = rot_z(np.radians(90))
        R180 = rot_z(np.radians(180))
        npt.assert_allclose(R90 @ R90, R180, atol=ATOL)

    def test_four_90_rotations_equal_identity(self):
        R = rot_x(np.radians(90))
        npt.assert_allclose(R @ R @ R @ R, np.eye(3), atol=ATOL)

    def test_opposite_rotations_cancel(self):
        theta = np.radians(53)
        npt.assert_allclose(rot_y(theta) @ rot_y(-theta), np.eye(3), atol=ATOL)

    def test_composed_rotation_is_valid(self):
        R = rot_x(np.radians(30)) @ rot_y(np.radians(45)) @ rot_z(np.radians(60))
        assert is_rot_matrix(R) is True

    def test_rotations_not_commutative(self):
        Rxy = rot_x(np.radians(90)) @ rot_y(np.radians(90))
        Ryx = rot_y(np.radians(90)) @ rot_x(np.radians(90))
        assert not np.allclose(Rxy, Ryx, atol=ATOL)

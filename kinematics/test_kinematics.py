import numpy as np
import numpy.testing as npt
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rigid_body'))

from kinematics import forward_kinematics_space, forward_kinematics_body

ATOL = 1e-10

# ---------------------------------------------------------------------------
# 3R planar robot setup (all joints revolve about Z, unit link lengths)
#
#   Joint locations at home:  q1=(0,0,0), q2=(1,0,0), q3=(2,0,0)
#   End-effector at home:     p=(3,0,0), R=I
# ---------------------------------------------------------------------------

M = np.array([
    [1, 0, 0, 3],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
], dtype=float)

# Space-frame screw axes: S_i = [omega; v] where v = -omega x q
S_LIST = [
    np.array([0, 0, 1, 0,  0, 0], dtype=float),  # joint at origin
    np.array([0, 0, 1, 0, -1, 0], dtype=float),  # joint at (1,0,0)
    np.array([0, 0, 1, 0, -2, 0], dtype=float),  # joint at (2,0,0)
]

# Body-frame screw axes: B_i = Ad(M^-1) * S_i
B_LIST = [
    np.array([0, 0, 1, 0, 3, 0], dtype=float),
    np.array([0, 0, 1, 0, 2, 0], dtype=float),
    np.array([0, 0, 1, 0, 1, 0], dtype=float),
]


# ---------------------------------------------------------------------------
# forward_kinematics_space
# ---------------------------------------------------------------------------
class TestForwardKinematicsSpace:
    def test_zero_angles_returns_home(self):
        """All joints at zero should return the home configuration M."""
        T = forward_kinematics_space(M, S_LIST, [0, 0, 0])
        npt.assert_allclose(T, M, atol=ATOL)

    def test_single_joint_rotation(self):
        """theta1 = pi/2, others zero: end-effector at (0, 3, 0)."""
        expected = np.array([
            [0, -1, 0, 0],
            [1,  0, 0, 3],
            [0,  0, 1, 0],
            [0,  0, 0, 1],
        ], dtype=float)
        T = forward_kinematics_space(M, S_LIST, [np.pi / 2, 0, 0])
        npt.assert_allclose(T, expected, atol=ATOL)

    def test_two_joints_at_pi_over_2(self):
        """theta1 = theta2 = pi/2: end-effector at (-2, 1, 0), rotated 180 deg."""
        expected = np.array([
            [-1,  0, 0, -2],
            [ 0, -1, 0,  1],
            [ 0,  0, 1,  0],
            [ 0,  0, 0,  1],
        ], dtype=float)
        T = forward_kinematics_space(M, S_LIST, [np.pi / 2, np.pi / 2, 0])
        npt.assert_allclose(T, expected, atol=ATOL)

    def test_all_joints_at_pi_over_2(self):
        """theta1 = theta2 = theta3 = pi/2: end-effector at (-1, 0, 0), rotated 270 deg."""
        expected = np.array([
            [ 0, 1, 0, -1],
            [-1, 0, 0,  0],
            [ 0, 0, 1,  0],
            [ 0, 0, 0,  1],
        ], dtype=float)
        T = forward_kinematics_space(M, S_LIST, [np.pi / 2, np.pi / 2, np.pi / 2])
        npt.assert_allclose(T, expected, atol=ATOL)

    def test_fold_back(self):
        """theta2 = pi: links 2 and 3 fold back. End-effector at (-1, 0, 0)."""
        expected = np.array([
            [-1,  0, 0, -1],
            [ 0, -1, 0,  0],
            [ 0,  0, 1,  0],
            [ 0,  0, 0,  1],
        ], dtype=float)
        T = forward_kinematics_space(M, S_LIST, [0, np.pi, 0])
        npt.assert_allclose(T, expected, atol=ATOL)


# ---------------------------------------------------------------------------
# forward_kinematics_body
# ---------------------------------------------------------------------------
class TestForwardKinematicsBody:
    def test_zero_angles_returns_home(self):
        """All joints at zero should return the home configuration M."""
        T = forward_kinematics_body(M, B_LIST, [0, 0, 0])
        npt.assert_allclose(T, M, atol=ATOL)

    def test_single_joint_rotation(self):
        """theta1 = pi/2, others zero: end-effector at (0, 3, 0)."""
        expected = np.array([
            [0, -1, 0, 0],
            [1,  0, 0, 3],
            [0,  0, 1, 0],
            [0,  0, 0, 1],
        ], dtype=float)
        T = forward_kinematics_body(M, B_LIST, [np.pi / 2, 0, 0])
        npt.assert_allclose(T, expected, atol=ATOL)

    def test_two_joints_at_pi_over_2(self):
        """theta1 = theta2 = pi/2: end-effector at (-2, 1, 0), rotated 180 deg."""
        expected = np.array([
            [-1,  0, 0, -2],
            [ 0, -1, 0,  1],
            [ 0,  0, 1,  0],
            [ 0,  0, 0,  1],
        ], dtype=float)
        T = forward_kinematics_body(M, B_LIST, [np.pi / 2, np.pi / 2, 0])
        npt.assert_allclose(T, expected, atol=ATOL)

    def test_all_joints_at_pi_over_2(self):
        """theta1 = theta2 = theta3 = pi/2: end-effector at (-1, 0, 0), rotated 270 deg."""
        expected = np.array([
            [ 0, 1, 0, -1],
            [-1, 0, 0,  0],
            [ 0, 0, 1,  0],
            [ 0, 0, 0,  1],
        ], dtype=float)
        T = forward_kinematics_body(M, B_LIST, [np.pi / 2, np.pi / 2, np.pi / 2])
        npt.assert_allclose(T, expected, atol=ATOL)

    def test_fold_back(self):
        """theta2 = pi: links 2 and 3 fold back. End-effector at (-1, 0, 0)."""
        expected = np.array([
            [-1,  0, 0, -1],
            [ 0, -1, 0,  0],
            [ 0,  0, 1,  0],
            [ 0,  0, 0,  1],
        ], dtype=float)
        T = forward_kinematics_body(M, B_LIST, [0, np.pi, 0])
        npt.assert_allclose(T, expected, atol=ATOL)


# ---------------------------------------------------------------------------
# Cross-check: space and body frames must agree
# ---------------------------------------------------------------------------
class TestSpaceBodyAgreement:
    def test_arbitrary_angles(self):
        """Space and body forward kinematics must produce the same result."""
        theta = [0.3, -0.7, 1.2]
        T_space = forward_kinematics_space(M, S_LIST, theta)
        T_body = forward_kinematics_body(M, B_LIST, theta)
        npt.assert_allclose(T_space, T_body, atol=ATOL)

    def test_negative_angles(self):
        """Agreement check with negative joint angles."""
        theta = [-np.pi / 3, -np.pi / 6, -np.pi / 4]
        T_space = forward_kinematics_space(M, S_LIST, theta)
        T_body = forward_kinematics_body(M, B_LIST, theta)
        npt.assert_allclose(T_space, T_body, atol=ATOL)

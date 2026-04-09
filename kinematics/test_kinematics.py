import numpy as np
import numpy.testing as npt
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rigid_body'))

from kinematics import (forward_kinematics_space, forward_kinematics_body,
                        jacobian_space, jacobian_body)
import transforms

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


# ---------------------------------------------------------------------------
# UR5 6-DOF robot setup (from visualizer.py / Modern Robotics Ch. 4)
# ---------------------------------------------------------------------------

W1 = 0.109
W2 = 0.082
L1 = 0.425
L2 = 0.392
H1 = 0.089
H2 = 0.095

M_UR5 = np.array([
    [-1, 0, 0, L1 + L2],
    [0, 0, 1, W1 + W2],
    [0, 1, 0, H1 - H2],
    [0, 0, 0, 1],
], dtype=float)

S_UR5 = [
    np.array([0, 0, 1, 0, 0, 0], dtype=float),
    np.array([0, 1, 0, -H1, 0, 0], dtype=float),
    np.array([0, 1, 0, -H1, 0, L1], dtype=float),
    np.array([0, 1, 0, -H1, 0, L1 + L2], dtype=float),
    np.array([0, 0, -1, 0, L1 + L2, 0], dtype=float),
    np.array([0, 1, 0, -(H1 - H2), 0, L1 + L2], dtype=float),
]

# Body-frame screws: B_i = Ad(M^{-1}) @ S_i
M_UR5_inv = np.linalg.inv(M_UR5)
Ad_M_inv = transforms.adjoint(M_UR5_inv)
B_UR5 = [Ad_M_inv @ s for s in S_UR5]

THETA_HOME = [0, 0, 0, 0, 0, 0]
THETA_RAND = [0.2, -0.5, 1.0, 0.8, -0.3, 0.6]


# ---------------------------------------------------------------------------
# jacobian_space
# ---------------------------------------------------------------------------
class TestJacobianSpace:
    def test_home_configuration(self):
        """At home (all zeros) the space Jacobian columns equal the screw axes."""
        Js = jacobian_space(S_UR5, THETA_HOME)
        expected = np.column_stack(S_UR5)
        assert Js.shape == (6, 6)
        npt.assert_allclose(Js, expected, atol=ATOL)

    def test_random_configuration_shape(self):
        """Space Jacobian at a random configuration should be 6×6."""
        Js = jacobian_space(S_UR5, THETA_RAND)
        assert Js.shape == (6, 6)


# ---------------------------------------------------------------------------
# jacobian_body
# ---------------------------------------------------------------------------
class TestJacobianBody:
    def test_home_configuration(self):
        """At home (all zeros) the body Jacobian columns equal the body screw axes."""
        Jb = jacobian_body(B_UR5, THETA_HOME)
        expected = np.column_stack(B_UR5)
        assert Jb.shape == (6, 6)
        npt.assert_allclose(Jb, expected, atol=ATOL)

    def test_random_configuration_shape(self):
        """Body Jacobian at a random configuration should be 6×6."""
        Jb = jacobian_body(B_UR5, THETA_RAND)
        assert Jb.shape == (6, 6)


# ---------------------------------------------------------------------------
# Cross-check: J_s = Ad(T) @ J_b
# ---------------------------------------------------------------------------
class TestJacobianAgreement:
    def test_space_body_relationship(self):
        """J_s must equal Ad(T_sb) @ J_b at any configuration."""
        Js = jacobian_space(S_UR5, THETA_RAND)
        Jb = jacobian_body(B_UR5, THETA_RAND)
        T = forward_kinematics_space(M_UR5, S_UR5, THETA_RAND)
        Ad_T = transforms.adjoint(T)
        npt.assert_allclose(Js, Ad_T @ Jb, atol=1e-8)

from ast import Pass
from math import sin, cos, acos
import numpy as np
from scipy.linalg import expm

"""Rotation matrix"""
def rot_x(theta):
    mat = np.array((
        [1, 0, 0],
        [0, cos(theta), -sin(theta)],
        [0, sin(theta), cos(theta)]
    ))
    return mat

def rot_y(theta):
    mat = np.array((
        [cos(theta), 0, sin(theta)],
        [0, 1, 0],
        [-sin(theta), 0, cos(theta)]
    ))
    return mat

def rot_z(theta):
    mat = np.array((
        [cos(theta), -sin(theta), 0],
        [sin(theta), cos(theta), 0],
        [0, 0, 1]
    ))
    return mat

def is_rot_matrix(R):
    """
    input R: n x n matrix
    
    Checks conditions:
    1. det(R) = 1
    2. Transpose(R) R = I
    """
    # not 2D matrix
    if len(R.shape) != 2:
        return False
    # not a 3 x 3 matrix
    m, n = R.shape
    if m != n or n != 3 or m != 3:
        return False
    
    res = np.isclose(np.linalg.det(R), 1) and np.allclose(np.matmul(R.T, R), np.identity(n))
    return bool(res)

"""Axis-Angle"""
def skew(omega):
    assert len(omega) == 3
    x, y, z = omega[0], omega[1], omega[2]
    mat = np.array((
       [0, -z, y],
       [z, 0, -x],
       [-y, x, 0] 
    ))
    return mat
    
def rodrigues(omega, theta):
    K = skew(omega)
    return np.eye(3) + sin(theta) * K + (1 - cos(theta)) * np.matmul(K, K)

def matrix_log(R):
    # theta
    theta = acos((np.trace(R) - 1) / 2)
    
    # axis
    vect = np.array(([R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]]))
    k = (1 / (2 * sin(theta))) * vect if 2 * sin(theta) != 0 else np.zeros(3)
    
    return k, theta

"""Motions and Twists"""
def homogeneous(R, p):
    """combine rotation + translation into 4x4"""
    p = p.reshape(3, 1)
    mat = np.concatenate((R, p), axis=1)
    new_row = np.array([[0, 0, 0, 1]])
    mat = np.append(mat, new_row, axis=0)
    return mat

def adjoint(T):
    """
    6x6 adjoint representation
    
    [R, 0]
    [[p]R, R]
    """
    R = T[:3, :3]
    p = T[:3, 3]
    skew_p = skew(p) # [p]
    coupling = skew_p @ R
    zero_arr = np.zeros((3, 3))
    
    upper = np.concatenate((R, zero_arr), axis=1)
    down = np.concatenate((coupling, R), axis=1)
    
    mat = np.concatenate((upper, down), axis=0)
    return mat

def se3_exp(twist, theta):
    """twist to transformation matrix"""
    omega = twist[: 3]
    skew_omega = skew(omega)
    v = twist[3:]
    v = v.reshape((3, 1))
    zero_arr = np.zeros((1, 4))
    mat = np.concatenate((skew_omega, v), axis=1)
    A = np.concatenate((mat, zero_arr), axis=0)
    
    eA = expm(A * theta)
    return eA
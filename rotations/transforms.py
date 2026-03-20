from math import sin, cos, radians
import numpy as np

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
import math
import numpy as np
from scipy.linalg import expm
import transforms

def forward_kinematics_space(M, screw_list, theta_list):
    assert len(screw_list) == len(theta_list)
    
    res = np.eye(4)
    for i in range(len(screw_list)):
        twist, theta = screw_list[i], theta_list[i]
        res = res @ transforms.se3_exp(twist, theta)
        
    return res @ M

def forward_kinematics_body(M, screw_list, theta_list):
    assert len(screw_list) == len(theta_list)
    
    res = np.eye(4)
    for i in range(len(screw_list)):
        twist, theta = screw_list[i], theta_list[i]
        res = res @ transforms.se3_exp(twist, theta)
    
    return M @ res

def jacobian_space(screw_list, theta_list):
    """6×n space Jacobian."""
    assert len(screw_list) == len(theta_list)
    J_s = np.zeros((6, len(screw_list)))
    for i in range(len(screw_list)):
        twist_i = screw_list[i]
        T_i = np.eye(4)
        for j in range(i):
            twist_j = screw_list[j]
            theta = theta_list[j]
            T_ij = transforms.se3_exp(twist_j, theta)
            T_i = T_i @ T_ij
        J_s[:, i] = transforms.adjoint(T_i) @ twist_i
            
    return J_s

def jacobian_body(screw_list, theta_list):
    """6×n body Jacobian."""
    assert len(screw_list) == len(theta_list)
    J_b = np.zeros((6, len(screw_list)))
    for i in range(len(screw_list)):
        twist_i = screw_list[i]
        T_i = np.eye(4)
        for j in range(len(screw_list) - 1, i, -1):
            twist_j = screw_list[j]
            theta = theta_list[j]
            T_ij = transforms.se3_exp(twist_j, -theta)
            T_i = T_i @ T_ij
        J_b[:, i] = transforms.adjoint(T_i) @ twist_i
    return J_b
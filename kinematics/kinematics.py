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
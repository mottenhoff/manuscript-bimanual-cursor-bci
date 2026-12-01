import numpy as np

def angle_between(vector):
    # Vector is 1 sample x 4 (2x 2D vectors).
    # Single input is required to apply per row
    # i.e. vector = [1 x (Left_x, left_y, right_x, right_y)]
    u, v = vector[:2], vector[2:]

    u_norm, v_norm = np.linalg.norm(u), np.linalg.norm(v)
    if u_norm == 0 or v_norm == 0:
        return np.pi
    
    u_unit = u / u_norm
    v_unit = v / v_norm

    dot = np.dot(u_unit, v_unit)
    dot = np.clip(dot, -1.0, 1.0)  # Handle rounding issues

    angle = np.arccos(dot)
    return angle

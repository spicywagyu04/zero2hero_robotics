"""
Robot Visualizer — interactive 3D skeleton plot for a 6-DOF robot.

Usage:
    python visualizer.py
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rigid_body'))

from kinematics import forward_kinematics_space
import transforms

# ---------------------------------------------------------------------------
# UR5 simplified parameters (from Modern Robotics, Chapter 4)
# All lengths in metres.  Home position: arm fully upright.
# ---------------------------------------------------------------------------

W1 = 0.109
W2 = 0.082
L1 = 0.425
L2 = 0.392
H1 = 0.089
H2 = 0.095


def _define_ur5_screws():
    """Return a list of six 6-D space-frame screw axes for the UR5.

    Each screw S = [omega; v] where v = -omega x q (q = joint position
    at home configuration).

    Joint axes at home (Modern Robotics convention):
        J1: revolute about +Z through origin
        J2: revolute about +Y at q = (0, W1, H1)
        J3: revolute about +Y at q = (L1, W1, H1)
        J4: revolute about +Y at q = (L1+L2, W1, H1)
        J5: revolute about -Z at q = (L1+L2, 0, H1-H2)
        J6: revolute about +Y at q = (L1+L2, W1+W2, H1-H2)
    """
    screws = [
        np.array([0, 0, 1, 0, 0, 0], dtype=float),
        np.array([0, 1, 0, -H1, 0, 0], dtype=float),
        np.array([0, 1, 0, -H1, 0, L1], dtype=float),
        np.array([0, 1, 0, -H1, 0, L1 + L2], dtype=float),
        np.array([0, 0, -1, 0, L1 + L2, 0], dtype=float),
        np.array([0, 1, 0, -(H1 - H2), 0, L1 + L2], dtype=float),
    ]
    return screws


def _define_ur5_home():
    """Return the 4x4 end-effector home configuration M for the UR5.

    At θ = 0 the end-effector frame (Modern Robotics convention) is:
        R = [[-1, 0, 0],    p = [L1+L2, W1+W2, H1-H2]
             [ 0, 0, 1],
             [ 0, 1, 0]]
    """
    return np.array([
        [-1, 0, 0, L1 + L2],
        [0, 0, 1, W1 + W2],
        [0, 1, 0, H1 - H2],
        [0, 0, 0, 1],
    ], dtype=float)


SCREW_AXES = _define_ur5_screws()
M_HOME = _define_ur5_home()

# ---------------------------------------------------------------------------
# Joint-position extraction
# ---------------------------------------------------------------------------

def get_joint_positions(screw_axes, theta_list, M):
    """Compute the 3-D position of every joint (and the end-effector).

    Returns an (n+2, 3) array: base, joint_1 … joint_n, end-effector.
    Strategy: for joint k the position is the origin of the frame obtained
    by applying only the first k exponentials to the home position of that
    joint.
    """
    assert len(screw_axes) == len(theta_list)

    # joint home positions
    joint_home_positions = [
        np.array([0, 0, 0]),
        np.array([0, W1, H1]),
        np.array([L1, W1, H1]),
        np.array([L1 + L2, W1, H1]),
        np.array([L1 + L2, 0, H1 - H2]), 
        np.array([L1 + L2, W1 + W2, H1 - H2]),
    ]

    res = []
    # base position
    res.append(np.array([0.0, 0.0, 0.0]))

    # calculate join positions
    T_k = np.eye(4)
    for k in range(len(screw_axes)):
        T_k = T_k @ transforms.se3_exp(screw_axes[k], theta_list[k])
        q_home = np.append(joint_home_positions[k], 1.0)
        pos = (T_k @ q_home)[:3]
        res.append(pos)

    # end effector position
    pose = forward_kinematics_space(M, screw_axes, theta_list)
    end_pos = pose[:3, 3]
    res.append(end_pos)

    return res

# ---------------------------------------------------------------------------
# 3-D plotting
# ---------------------------------------------------------------------------

def plot_robot(ax, positions):
    """Draw the robot skeleton on a matplotlib 3-D axes object.

    Parameters
    ----------
    ax : Axes3D
        The matplotlib 3-D axes to draw on.
    positions : list of ndarray, each shape (3,)
        Ordered joint/end-effector positions from ``get_joint_positions``.
    """
    ax.cla()

    pts = np.array(positions)  # (n, 3)
    xs, ys, zs = pts[:, 0], pts[:, 1], pts[:, 2]

    # Draw links (lines between consecutive joints).
    ax.plot(xs, ys, zs, '-o', color='royalblue', linewidth=2,
            markersize=6, markerfacecolor='white', markeredgecolor='royalblue',
            label='links')

    # Highlight the base (green) and end-effector (red).
    ax.scatter(*pts[0], color='green', s=80, zorder=5, label='base')
    ax.scatter(*pts[-1], color='red', s=80, zorder=5, label='EE')

    # Axis labels.
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('UR5 Robot Visualizer')

    # Equal aspect ratio: find the bounding cube and apply to all axes.
    max_range = max(pts.max(axis=0) - pts.min(axis=0)) / 2.0
    max_range = max(max_range, 0.15)  # minimum range so home config isn't tiny
    mid = pts.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    ax.legend(loc='upper left', fontsize='small')


# ---------------------------------------------------------------------------
# Interactive slider UI
# ---------------------------------------------------------------------------

_SLIDER_HEIGHT = 0.025
_SLIDER_PAD = 0.015
_NUM_JOINTS = 6
# Total vertical space reserved for sliders at the bottom of the figure.
_SLIDER_REGION = _NUM_JOINTS * (_SLIDER_HEIGHT + _SLIDER_PAD) + 0.04


def build_slider_figure():
    """Create a matplotlib figure with a 3-D viewport and six angle sliders.

    Returns (fig, ax_3d, sliders) where *sliders* is a list of six
    ``matplotlib.widgets.Slider`` objects, one per joint.
    """
    fig = plt.figure(figsize=(10, 8))

    # 3-D axes occupies the upper portion of the figure.
    ax_3d = fig.add_axes([0.05, _SLIDER_REGION + 0.02, 0.9, 0.95 - _SLIDER_REGION],
                         projection='3d')

    # One horizontal slider per joint, stacked from bottom.
    sliders = []
    for i in range(_NUM_JOINTS):
        bottom = 0.03 + i * (_SLIDER_HEIGHT + _SLIDER_PAD)
        ax_slider = fig.add_axes([0.2, bottom, 0.65, _SLIDER_HEIGHT])
        s = Slider(
            ax_slider,
            f'J{_NUM_JOINTS - i}',          # label (J6 at bottom, J1 at top)
            valmin=-np.pi,
            valmax=np.pi,
            valinit=0.0,
            valstep=0.01,
        )
        sliders.append(s)

    # Reverse so sliders[0] corresponds to J1, sliders[5] to J6.
    sliders = sliders[::-1]

    return fig, ax_3d, sliders


def on_slider_change(val, ax, sliders):
    """Callback invoked whenever any slider moves.

    Reads all six slider values, recomputes FK, and redraws the robot.
    """
    theta_list = [s.val for s in sliders]
    positions = get_joint_positions(SCREW_AXES, theta_list, M_HOME)
    plot_robot(ax, positions)
    ax.figure.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    fig, ax_3d, sliders = build_slider_figure()

    # Draw the robot in its home configuration.
    theta_init = [0.0] * 6
    positions = get_joint_positions(SCREW_AXES, theta_init, M_HOME)
    plot_robot(ax_3d, positions)

    # Wire up sliders — use a factory to avoid late-binding closure issues.
    for s in sliders:
        s.on_changed(lambda val, _ax=ax_3d, _sl=sliders: on_slider_change(val, _ax, _sl))

    plt.show()


if __name__ == "__main__":
    main()

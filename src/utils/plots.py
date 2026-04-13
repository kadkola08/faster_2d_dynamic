import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from utils.trajOpt import interpolate_bezier


def draw_drone(ax, x, y, size=10, color='black'):
    artists = []
    if size <= 0:
        size = 10
    line1, = ax.plot([x - size, x + size], [y - size, y + size],
                     color=color, linewidth=3)
    line2, = ax.plot([x - size, x + size], [y + size, y - size],
                     color=color, linewidth=3)
    artists.extend([line1, line2])
    circle_radius = size * 0.5
    for dx, dy in [(-size, -size), (-size, size), (size, -size), (size, size)]:
        circ = patches.Circle((x + dx, y + dy), radius=circle_radius, color=color)
        ax.add_patch(circ)
        artists.append(circ)
    return artists


def draw_obstacles(ax, obstacle_snapshot):
    """Draw dynamic obstacles as orange filled circles."""
    artists = []
    for (cx, cy, r) in obstacle_snapshot:
        circ = patches.Circle((cx, cy), r,
                               facecolor='orange', edgecolor='darkorange',
                               alpha=0.7, zorder=6)
        ax.add_patch(circ)
        artists.append(circ)
    return artists


def get_dynamic_info_for_frame(frame, dynamic_info_history):
    """Return the most recent dynamic_info at or before this frame."""
    info = None
    for replanned_frame, d_info in dynamic_info_history:
        if replanned_frame <= frame:
            info = d_info
        else:
            break
    if info is None and len(dynamic_info_history) > 0:
        info = dynamic_info_history[0][1]
    return info

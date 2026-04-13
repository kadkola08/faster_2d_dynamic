#!/usr/bin/env python3
"""
Dynamic obstacle replanner — FASTER-2D with moving circular obstacles.

The occupancy grid is rebuilt every timestep from moving circle positions;
no static map image is needed.  The QP trajectory optimizer and A* planner
are identical to the original faster_2d implementation.

Run from the repo root:
    cd /path/to/faster_2d_dynamic
    python3 src/dynamic_replanner.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
from matplotlib.animation import PillowWriter
import os

from utils.astarClass import AStarPlanner
from utils.trajOpt import generate_qp_traj, triple_intg_dynamics
from utils.plots import draw_drone, draw_obstacles, get_dynamic_info_for_frame
from utils.dynamic_map import DynamicMap


# ---------------------------------------------------------------------------
# Scene setup
# ---------------------------------------------------------------------------

def build_scene(grid_size, start, goal):
    """
    Create a DynamicMap with a modest set of obstacles.

    Obstacles are kept well clear of start/goal so the initial QP solve
    has a feasible corridor.  Dynamic obstacles drift across the path during
    the simulation, forcing reactive replanning.
    """
    dyn_map = DynamicMap(grid_size=grid_size, seed=7)

    # (x,   y,   r,   vx,   vy)  — velocities in grid-cells / second
    obstacles = [
        # Dynamic — cross the start→goal diagonal during the run
        (150, 150,  18,   60,   50),
        (250, 200,  16,  -55,   65),
        (200, 280,  18,   50,  -60),
        (320, 300,  15,   60,   55),
        (180, 320,  14,  -50,   70),
        # Static pillars — off the main diagonal
        (100, 300,  20,    0,    0),
        (300,  80,  20,    0,    0),
    ]
    for x, y, r, vx, vy in obstacles:
        dyn_map.add_obstacle(x, y, r, vx, vy)

    return dyn_map


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------

def animate(grid_size, state_seq, obstacle_history, dt,
            robot_radius, dynamic_info_history, goal, save_dir="images"):

    fig, ax = plt.subplots(figsize=(9, 9))
    os.makedirs(os.path.join(save_dir, "frames"), exist_ok=True)

    def update(frame):
        ax.clear()
        ax.set_xlim(0, grid_size)
        ax.set_ylim(0, grid_size)
        ax.set_aspect('equal')
        ax.set_facecolor('#f5f5f5')

        # Draw obstacles
        obs_snap = obstacle_history[min(frame, len(obstacle_history) - 1)]
        draw_obstacles(ax, obs_snap)

        # Draw most recent plan
        info = get_dynamic_info_for_frame(frame, dynamic_info_history)
        if info is not None:
            waypoints = info.get("waypoints", [])
            if waypoints:
                wx, wy = zip(*waypoints)
                ax.scatter(wx, wy, color='green', s=25, zorder=7, label="Waypoints")

            traj = info.get("traj", ([], []))
            if traj[0]:
                ax.plot(traj[0], traj[1], color='red', linewidth=2,
                        zorder=8, label="Planned traj")

            for idx, poly in enumerate(info.get("polygons", [])):
                if poly is not None and len(poly) > 0:
                    pc = np.vstack([poly, poly[0]])
                    ax.fill(pc[:, 0], pc[:, 1],
                            facecolor='royalblue', edgecolor='royalblue',
                            alpha=0.15, zorder=3,
                            label="Corridor" if idx == 0 else None)

        # Draw goal
        ax.scatter(*goal, color='gold', marker='*', s=400, zorder=10, label="Goal")

        # Draw robot
        state = state_seq[frame]
        x, y  = state[0], state[3]
        vx, vy = state[1], state[4]
        draw_drone(ax, x, y, robot_radius, color='navy')

        # HUD
        t_str = f"t = {frame * dt:.2f} s    |v| = {np.hypot(vx, vy):.1f}"
        ax.text(0.02, 0.98, t_str, transform=ax.transAxes,
                va='top', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

        ax.set_title("FASTER-2D  —  Dynamic Obstacles", fontsize=13)
        ax.set_xlabel("x (grid cells)")
        ax.set_ylabel("y (grid cells)")

        handles, labels = ax.get_legend_handles_labels()
        ax.legend(dict(zip(labels, handles)).values(),
                  dict(zip(labels, handles)).keys(),
                  loc='lower right', fontsize=9)

        fig.savefig(
            os.path.join(save_dir, "frames", f"frame_{frame:04d}.png"),
            dpi=120, bbox_inches='tight',
        )
        return []

    ani = animation.FuncAnimation(
        fig, update, frames=len(state_seq), interval=dt * 5000, blit=False
    )
    gif_path = os.path.join(save_dir, "dynamic_replanner.gif")
    ani.save(gif_path, writer=PillowWriter(fps=8), dpi=120)
    print(f"Saved animation → {gif_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # --- Parameters ---
    grid_size       = 400
    robot_radius    = 6
    dt              = 0.05      # seconds per timestep
    total_timesteps = 200
    replan_interval = 3         # replan every N timesteps
    num_waypoints   = 7
    total_N         = 20        # optimisation horizon (discretisation points)
    box             = np.array([[30, 30]])
    goal_vel        = [0.0, 0.0]
    goal_acc        = [0.0, 0.0]

    start = (20,  20)
    goal  = (370, 360)

    # --- Build dynamic map ---
    dyn_map = build_scene(grid_size, start, goal)

    # --- Initial plan ---
    grid = dyn_map.get_grid()
    planner = AStarPlanner(grid, robot_radius=robot_radius)
    full_path = planner.plan(start, goal)
    if full_path is None:
        raise RuntimeError("A* could not find an initial path — try a different seed or fewer obstacles.")

    indices   = np.linspace(0, len(full_path) - 1, num_waypoints, dtype=int)
    waypoints = np.array(full_path)[indices]

    result = generate_qp_traj(
        grid, waypoints, box, total_N, dt,
        [0.0, 0.0], [0.0, 0.0], goal_vel, goal_acc, robot_radius=0
    )
    if result is None:
        raise RuntimeError(
            "Initial QP solve failed — try moving obstacles away from the start "
            "or reducing their radii."
        )
    traj, polygons, jerks, bezier_pts, intervals = result

    # --- State initialisation ---
    x0       = np.zeros(6)
    x0[0]    = waypoints[0][0]
    x0[3]    = waypoints[0][1]
    current_state = x0.copy()
    state_seq     = [x0.copy()]

    obstacle_history     = [dyn_map.get_snapshot()]
    dynamic_info_history = [(0, {"waypoints": waypoints.tolist(),
                                 "traj": traj,
                                 "polygons": polygons})]
    local_idx = 0

    # --- Simulation loop ---
    for t in range(total_timesteps):

        # Bounds guard — keep replaying last jerk if plan ran out
        if local_idx >= len(jerks):
            local_idx = len(jerks) - 1

        # Apply jerk → advance robot state
        u = jerks[local_idx]
        local_idx += 1
        current_state = triple_intg_dynamics(dt, current_state, np.array(u))
        state_seq.append(current_state.copy())

        # Advance dynamic obstacles
        dyn_map.step(dt)
        obstacle_history.append(dyn_map.get_snapshot())

        current_pos = (current_state[0], current_state[3])
        current_vel = (current_state[1], current_state[4])
        current_acc = (current_state[2], current_state[5])

        # Goal check
        if np.linalg.norm(np.array(current_pos) - np.array(goal)) < 12:
            print(f"Goal reached at timestep {t}  ({t * dt:.2f} s)")
            break

        # Replan
        if t % replan_interval == 0:
            grid = dyn_map.get_grid()
            local_planner = AStarPlanner(grid, robot_radius=robot_radius)
            path = local_planner.plan(current_pos, goal)

            if path is not None and len(path) >= 2:
                indices   = np.linspace(0, len(path) - 1, num_waypoints, dtype=int)
                waypoints = np.array(path)[indices]

                result = generate_qp_traj(
                    grid, waypoints, box, total_N, dt,
                    current_vel, current_acc,
                    goal_vel, goal_acc, robot_radius=0
                )
                if result is not None:
                    traj, polygons, jerks, bezier_pts, intervals = result
                    local_idx = 0
                    dynamic_info_history.append((
                        len(state_seq) - 1,
                        {"waypoints": waypoints.tolist(),
                         "traj": traj,
                         "polygons": polygons}
                    ))

    print(f"Simulation ended after {len(state_seq)} steps  ({(len(state_seq)-1)*dt:.2f} s)")

    animate(grid_size, state_seq, obstacle_history, dt,
            robot_radius, dynamic_info_history, goal)


if __name__ == "__main__":
    main()

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from utils.decomp import ellipsoidDecomp, polygons_for_plotting

def bezier_curve(t, p0, p1, p2, p3):
    # Cubic Bézier curve 
    return (1-t)**3 * p0 + 3*(1-t)**2 * t * p1 + 3*(1-t) * t**2 * p2 + t**3 * p3
    
def interpolate_bezier(control_pts, num_samples):

    # Interpolate a cubic Bézier curve defined by four control points.
    x_points = []
    y_points = []
    for i in range(num_samples + 1):
        t = i / float(num_samples)
        r0, r1, r2, r3 = control_pts
        x = bezier_curve(t, r0[0], r1[0], r2[0], r3[0])
        y = bezier_curve(t, r0[1], r1[1], r2[1], r3[1])
        x_points.append(x)
        y_points.append(y)

    return x_points, y_points

def shrink_polyhedron(A, b, robot_radius):
    A_new = np.copy(A)
    b_new = np.copy(b)
    for i in range(A.shape[0]):
        norm_ai = np.linalg.norm(A[i])
        b_new[i] = b[i] - robot_radius * norm_ai
    return A_new, b_new


def triple_intg_dynamics(dt, x_prev, u):
    """
    Discrete-time dynamics for a 2D triple integrator.
    
    x_prev: 6x1 state vector [x, vx, ax, y, vy, ay]^T.
    u: 2x1 control vector [jerk_x, jerk_y]^T.
    
    Returns:
      x_next: 6x1 state vector at the next time step.
    """
    
    A = np.array([[1, dt, 0.5*dt**2],
                  [0, 1, dt],
                  [0, 0, 1]])
    
    A_d = np.block([
        [A, np.zeros((3, 3))],
        [np.zeros((3, 3)), A]
    ])
    
    B = np.array([[dt**3/6],
                  [0.5*dt**2],
                  [dt]])
    
    B_d = np.block([
        [B, np.zeros((3, 1))],
        [np.zeros((3, 1)), B]
    ])
    x_next = A_d @ x_prev + B_d @ u

    return x_next


def solve_miqp_trajectory(waypoints, corridors, total_N, dt, start_vel, start_acc, goal_vel, goal_acc):
    """
    Solve for a 2D trajectory that must exactly hit a set of given waypoints waypoints and,
    in between, lie within specified convex corridors. We use triple integrator dynamics:
    
      xₖ₊₁ = A_d * xₖ + B_d * uₖ,
    
    with xₖ = [position, velocity, acceleration]ᵀ and uₖ the jerk.
    
    This version adds additional constraints based on a cubic Bézier representation for
    each interval. In each interval (of duration dt) the cubic polynomial is equivalently
    expressed as a Bézier curve with four control points. By constraining these control points
    to lie within a safe convex region—and by allowing the optimizer to choose (via binary variables)
    which corridor (polyhedron) to use—we guarantee that the entire trajectory segment is safe.
    
    Parameters:
      waypoints      : Array of n 2D waypoints (e.g. shape (n,2)).
      corridors : List of n-1 elements, one per segment between waypoints.
                  Each element is a list of one or more polyhedra. A polyhedron is a tuple (A_poly, b_poly),
                  where A_poly is a matrix (each row a constraint) and b_poly a vector.
      total_N   : Total number of discretization points for the entire trajectory.
      dt        : Time step.
      start_vel, start_acc, goal_vel, goal_acc : Boundary velocity and acceleration (2D lists).
      
    Returns:
      traj         : List of (x, y) positions.
      vel          : List of (vx, vy) velocities.
      acc          : List of (ax, ay) accelerations.
      jerks        : List of (jx, jy) jerk values.
      bezier_pts   : List of tuples of Bézier control points for each interval,
                     where each element is ((r0_x, r0_y), (r1_x, r1_y), (r2_x, r2_y), (r3_x, r3_y)).
      bin_alloc    : Dictionary mapping (seg, i) to a list of binary variable values,
                     where 'seg' is the corridor segment index and 'i' the interval index.
    """

    n_waypoints = len(waypoints)
    # Evenly distribute indices at which the trajectory must hit the waypoints.
    indices = [int(i * (total_N - 1) / (n_waypoints - 1)) for i in range(n_waypoints)]
    
    m = gp.Model("trajectory_with_waypoints")
    # Optional: m.Params.OutputFlag = 0  # silence solver output if desired
    
    # Dynamics matrices for a triple integrator (one axis).
    A_d = np.array([[1, dt, 0.5*dt**2],
                    [0, 1, dt],
                    [0, 0, 1]])
    B_d = np.array([[dt**3/6],
                    [0.5*dt**2],
                    [dt]])
    
    # Create state variables for each discretization point for x and y.
    x_vars, y_vars = [], []
    vx_vars, vy_vars = [], []
    ax_vars, ay_vars = [], []
    for i in range(total_N):
        x_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"x_{i}"))
        y_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"y_{i}"))
        vx_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"vx_{i}"))
        vy_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"vy_{i}"))
        ax_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"ax_{i}"))
        ay_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"ay_{i}"))
    m.update()
    
    # Create control (jerk) variables for each interval.
    jx_vars, jy_vars = [], []
    for i in range(total_N - 1):
        jx_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"jx_{i}"))
        jy_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"jy_{i}"))
    m.update()
    
    # Set boundary conditions for the state.
    m.addConstr(x_vars[0] == waypoints[0][0], name="start_x")
    m.addConstr(y_vars[0] == waypoints[0][1], name="start_y")
    m.addConstr(vx_vars[0] == start_vel[0], name="start_vx")
    m.addConstr(vy_vars[0] == start_vel[1], name="start_vy")
    m.addConstr(ax_vars[0] == start_acc[0], name="start_ax")
    m.addConstr(ay_vars[0] == start_acc[1], name="start_ay")
    
    m.addConstr(x_vars[total_N-1] == waypoints[-1][0], name="goal_x")
    m.addConstr(y_vars[total_N-1] == waypoints[-1][1], name="goal_y")
    m.addConstr(vx_vars[total_N-1] == goal_vel[0], name="goal_vx")
    m.addConstr(vy_vars[total_N-1] == goal_vel[1], name="goal_vy")
    m.addConstr(ax_vars[total_N-1] == goal_acc[0], name="goal_ax")
    m.addConstr(ay_vars[total_N-1] == goal_acc[1], name="goal_ay")
    
    # # Force the trajectory to hit the intermediate waypoints exactly.
    # for idx, pt in zip(indices[1:-1], waypoints[1:-1]):
    #     m.addConstr(x_vars[idx] == pt[0], name=f"wp_x_{idx}")
    #     m.addConstr(y_vars[idx] == pt[1], name=f"wp_y_{idx}")
    
    # Add state-space dynamics constraints for each interval.
    for i in range(total_N - 1):
        # x dynamics: [x, vx, ax]_i+1 = A_d * [x, vx, ax]_i + B_d * jx_i
        m.addConstr(x_vars[i+1] == A_d[0,0]*x_vars[i] + A_d[0,1]*vx_vars[i] + A_d[0,2]*ax_vars[i] + B_d[0,0]*jx_vars[i],
                    name=f"x_dyn_{i}")
        m.addConstr(vx_vars[i+1] == A_d[1,0]*x_vars[i] + A_d[1,1]*vx_vars[i] + A_d[1,2]*ax_vars[i] + B_d[1,0]*jx_vars[i],
                    name=f"vx_dyn_{i}")
        m.addConstr(ax_vars[i+1] == A_d[2,0]*x_vars[i] + A_d[2,1]*vx_vars[i] + A_d[2,2]*ax_vars[i] + B_d[2,0]*jx_vars[i],
                    name=f"ax_dyn_{i}")
        # y dynamics.
        m.addConstr(y_vars[i+1] == A_d[0,0]*y_vars[i] + A_d[0,1]*vy_vars[i] + A_d[0,2]*ay_vars[i] + B_d[0,0]*jy_vars[i],
                    name=f"y_dyn_{i}")
        m.addConstr(vy_vars[i+1] == A_d[1,0]*y_vars[i] + A_d[1,1]*vy_vars[i] + A_d[1,2]*ay_vars[i] + B_d[1,0]*jy_vars[i],
                    name=f"vy_dyn_{i}")
        m.addConstr(ay_vars[i+1] == A_d[2,0]*y_vars[i] + A_d[2,1]*vy_vars[i] + A_d[2,2]*ay_vars[i] + B_d[2,0]*jy_vars[i],
                    name=f"ay_dyn_{i}")
    
    # ---------------------------
    # Add Bézier control point constraints.
    # The cubic polynomial in each interval is:
    #   x(τ) = d + c τ + b τ² + a τ³,
    # where d = x[i], c = vx[i], b = 0.5 * ax[i], a = jx[i]/6.
    # Its equivalent cubic Bézier representation for τ in [0, dt] is:
    #   r0 = d,
    #   r1 = d + (c * dt)/3,
    #   r2 = d + (2 * c * dt)/3 + (ax[i] * dt²)/6,
    #   r3 = d + c * dt + 0.5 * ax[i] * dt² + (jx[i] * dt³)/6.
    # Similarly for y.
    #
    # Create new variables for the control points for each interval.
    r0_x, r1_x, r2_x, r3_x = [], [], [], []
    r0_y, r1_y, r2_y, r3_y = [], [], [], []
    for i in range(total_N - 1):
        r0_x.append(m.addVar(lb=-GRB.INFINITY, name=f"r0_x_{i}"))
        r1_x.append(m.addVar(lb=-GRB.INFINITY, name=f"r1_x_{i}"))
        r2_x.append(m.addVar(lb=-GRB.INFINITY, name=f"r2_x_{i}"))
        r3_x.append(m.addVar(lb=-GRB.INFINITY, name=f"r3_x_{i}"))
        r0_y.append(m.addVar(lb=-GRB.INFINITY, name=f"r0_y_{i}"))
        r1_y.append(m.addVar(lb=-GRB.INFINITY, name=f"r1_y_{i}"))
        r2_y.append(m.addVar(lb=-GRB.INFINITY, name=f"r2_y_{i}"))
        r3_y.append(m.addVar(lb=-GRB.INFINITY, name=f"r3_y_{i}"))
    m.update()
    
    for i in range(total_N - 1):
        # For x dimension.
        m.addConstr(r0_x[i] == x_vars[i], name=f"bez_r0_x_{i}")
        m.addConstr(r1_x[i] == x_vars[i] + (vx_vars[i]*dt)/3, name=f"bez_r1_x_{i}")
        m.addConstr(r2_x[i] == x_vars[i] + (2*vx_vars[i]*dt)/3 + (ax_vars[i]*dt**2)/6, name=f"bez_r2_x_{i}")
        m.addConstr(r3_x[i] == x_vars[i] + vx_vars[i]*dt + 0.5*ax_vars[i]*dt**2 + (jx_vars[i]*dt**3)/6, name=f"bez_r3_x_{i}")
        # For y dimension.
        m.addConstr(r0_y[i] == y_vars[i], name=f"bez_r0_y_{i}")
        m.addConstr(r1_y[i] == y_vars[i] + (vy_vars[i]*dt)/3, name=f"bez_r1_y_{i}")
        m.addConstr(r2_y[i] == y_vars[i] + (2*vy_vars[i]*dt)/3 + (ay_vars[i]*dt**2)/6, name=f"bez_r2_y_{i}")
        m.addConstr(r3_y[i] == y_vars[i] + vy_vars[i]*dt + 0.5*ay_vars[i]*dt**2 + (jy_vars[i]*dt**3)/6, name=f"bez_r3_y_{i}")
    

    # ---------------------------
    # Add MIQP-based safety constraints using binary variables for free interval allocation.
    # For each interval i (from 0 to total_N-2), allow the optimizer to choose among
    # candidate polyhedra provided in "corridors" (which is now a list of polyhedra for the entire trajectory).
    #
    # For each interval i:
    #   - Let poly_list be the candidate polyhedra (each is (A_poly, b_poly)).
    #   - Create binary variables b_{i,p} for p = 0,...,P-1 (where P = len(poly_list)).
    #   - Enforce sum_{p} b_{i,p} >= 1.
    #   - Then, for each candidate p, for every constraint row j and for each Bézier control point,
    #         float(A_poly[j, 0])*r_cp_x + float(A_poly[j, 1])*r_cp_y <= float(b_poly[j]) + M_val*(1 - b_{i,p})
    #
    M_val = 1e6
    # Ensure corridors is a list of candidate polyhedra.
    if not isinstance(corridors, list):
        corridors = [corridors]
    poly_list = corridors  # Use the same candidate list for every interval.
    P = len(poly_list)
    # Dictionary to store binary variable objects for each interval.
    bin_vars_dict = {}  # keys: interval index i, value: list of binary variable objects
    for i in range(total_N - 1):
        b_vars = []
        for p in range(P):
            b_var = m.addVar(vtype=GRB.BINARY, name=f"b_i{i}_p{p}")
            b_vars.append(b_var)
        m.addConstr(gp.quicksum(b_vars) >= 1, name=f"b_sum_i{i}")
        bin_vars_dict[i] = b_vars
        # For each candidate polyhedron, enforce corridor constraints conditionally on b_vars.
        for p in range(P):
            A_poly, b_poly = poly_list[p]  # A_poly shape: (num_constraints, 2), b_poly shape: (num_constraints,)
            for j in range(A_poly.shape[0]):
                m.addConstr(
                    float(A_poly[j, 0])*r0_x[i] + float(A_poly[j, 1])*r0_y[i]
                    <= float(b_poly[j]) + M_val*(1 - b_vars[p]),
                    name=f"MIQP_i{i}_p{p}_r0_{j}"
                )
                m.addConstr(
                    float(A_poly[j, 0])*r1_x[i] + float(A_poly[j, 1])*r1_y[i]
                    <= float(b_poly[j]) + M_val*(1 - b_vars[p]),
                    name=f"MIQP_i{i}_p{p}_r1_{j}"
                )
                m.addConstr(
                    float(A_poly[j, 0])*r2_x[i] + float(A_poly[j, 1])*r2_y[i]
                    <= float(b_poly[j]) + M_val*(1 - b_vars[p]),
                    name=f"MIQP_i{i}_p{p}_r2_{j}"
                )
                m.addConstr(
                    float(A_poly[j, 0])*r3_x[i] + float(A_poly[j, 1])*r3_y[i]
                    <= float(b_poly[j]) + M_val*(1 - b_vars[p]),
                    name=f"MIQP_i{i}_p{p}_r3_{j}"
                )
    m.update()

    # ---------------------------
    # Set the objective
    obj = gp.QuadExpr()
    for i in range(total_N - 1):
        obj.add(jx_vars[i]*jx_vars[i] + jy_vars[i]*jy_vars[i])
    m.setObjective(obj, GRB.MINIMIZE)
    
    m.optimize()
    
    if m.status == GRB.OPTIMAL:
        traj = [(x_vars[i].X, y_vars[i].X) for i in range(total_N)]
        vel = [(vx_vars[i].X, vy_vars[i].X) for i in range(total_N)]
        acc = [(ax_vars[i].X, ay_vars[i].X) for i in range(total_N)]
        jerks = [(jx_vars[i].X, jy_vars[i].X) for i in range(total_N - 1)]

        # Gather Bézier control points for each interval.
        bezier_pts = []
        for i in range(total_N - 1):
            cp = ((r0_x[i].X, r0_y[i].X),
                  (r1_x[i].X, r1_y[i].X),
                  (r2_x[i].X, r2_y[i].X),
                  (r3_x[i].X, r3_y[i].X))
            bezier_pts.append(cp)

        # Retrieve binary allocation values.
        bin_alloc = {}
        for key, b_list in bin_vars_dict.items():
            # key is (seg, i) where seg is corridor segment and i is interval index.
            bin_alloc[key] = [b.X for b in b_list]
            
        return traj, vel, acc, jerks, bezier_pts, bin_alloc
    else:
        print("No optimal solution found.")
        return None
    

def generate_miqp_traj(grid, waypoints, box, total_N, dt, start_vel, start_acc, goal_vel, goal_acc, robot_radius=0):
    
    A_all, b_all = ellipsoidDecomp(waypoints, box, grid)

    corridors = []
    A_shrunk_list = []
    b_shrunk_list = []

    if robot_radius > 0:
        for A, b in zip(A_all, b_all):
            A_shrunk, b_shrunk = shrink_polyhedron(A, b, robot_radius)
            A_shrunk_list.append(A_shrunk)
            b_shrunk_list.append(b_shrunk)
            corridors.append((A_shrunk, b_shrunk))
        polygons = polygons_for_plotting(A_shrunk_list, b_shrunk_list)
    else:
        corridors = [(A, b) for A, b in zip(A_all, b_all)]
        polygons = polygons_for_plotting(A_all, b_all)

    intervals, vel, acc, jerks, bezier_pts, bin_alloc = solve_miqp_trajectory(waypoints, corridors, total_N, dt, start_vel, start_acc, goal_vel, goal_acc)

    traj_interp_x = []
    traj_interp_y = []
    for cp in bezier_pts:
        # cp is a tuple: ((r0_x, r0_y), (r1_x, r1_y), (r2_x, r2_y), (r3_x, r3_y))
        curve_x, curve_y = interpolate_bezier(cp, num_samples=30)
        traj_interp_x.extend(curve_x)
        traj_interp_y.extend(curve_y)

    traj = (traj_interp_x, traj_interp_y)

    return traj, polygons, jerks, bezier_pts, intervals


def shrink_polyhedron(A, b, robot_radius):
    A_new = np.copy(A)
    b_new = np.copy(b)
    for i in range(A.shape[0]):
        norm_ai = np.linalg.norm(A[i])
        b_new[i] = b[i] - robot_radius * norm_ai
    return A_new, b_new









#################################################################################################
############################################# QP ################################################
#################################################################################################


def solve_qp_trajectory(waypoints, corridors, total_N, dt, start_vel, start_acc, goal_vel, goal_acc):
    """
    Solve for a 2D trajectory that must exactly hit a set of given waypoints waypoints and,
    in between, lie within specified convex corridors. We use triple integrator dynamics:
    
      xₖ₊₁ = A_d * xₖ + B_d * uₖ,
    
    with xₖ = [position, velocity, acceleration]ᵀ and uₖ the jerk.
    
    This version adds additional constraints based on a cubic Bézier representation for
    each interval. In each interval (of duration dt) the cubic polynomial is equivalently
    expressed as a Bézier curve with four control points. By constraining these control points
    to lie inside a safe convex region (obtained from a convex decomposition), we guarantee
    that the entire trajectory segment lies in the safe corridor.
    
    Parameters:
      waypoints      : Array of n 2D waypoints (e.g. shape (n,2)).
      corridors : List of n-1 pairs (A_seg, b_seg), one per segment.
      total_N   : Total number of discretization points for the entire trajectory.
      dt        : Time step.
      start_vel, start_acc, goal_vel, goal_acc : Boundary velocity and acceleration (2D lists).
      
    Returns:
      traj      : List of (x, y) positions.
    """
    import numpy as np
    import gurobipy as gp
    from gurobipy import GRB

    n_waypoints = len(waypoints)
    # Evenly distribute indices at which the trajectory must hit the waypoints.
    indices = [int(i * (total_N - 1) / (n_waypoints - 1)) for i in range(n_waypoints)]
    
    m = gp.Model("trajectory_with_waypoints")
    m.Params.OutputFlag = 0

    # Dynamics matrices for a triple integrator (one axis).
    A_d = np.array([[1, dt, 0.5*dt**2],
                    [0, 1, dt],
                    [0, 0, 1]])
    B_d = np.array([[dt**3/6],
                    [0.5*dt**2],
                    [dt]])
    
    # Create state variables for each discretization point for x and y.
    x_vars, y_vars = [], []
    vx_vars, vy_vars = [], []
    ax_vars, ay_vars = [], []
    for i in range(total_N):
        x_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"x_{i}"))
        y_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"y_{i}"))
        vx_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"vx_{i}"))
        vy_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"vy_{i}"))
        ax_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"ax_{i}"))
        ay_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"ay_{i}"))
    m.update()
    
    # Create control (jerk) variables for each interval.
    jx_vars, jy_vars = [], []
    for i in range(total_N - 1):
        jx_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"jx_{i}"))
        jy_vars.append(m.addVar(lb=-GRB.INFINITY, name=f"jy_{i}"))
    m.update()
    
    # Set boundary conditions for the state.
    m.addConstr(x_vars[0] == waypoints[0][0], name="start_x")
    m.addConstr(y_vars[0] == waypoints[0][1], name="start_y")
    m.addConstr(vx_vars[0] == start_vel[0], name="start_vx")
    m.addConstr(vy_vars[0] == start_vel[1], name="start_vy")
    m.addConstr(ax_vars[0] == start_acc[0], name="start_ax")
    m.addConstr(ay_vars[0] == start_acc[1], name="start_ay")
    
    m.addConstr(x_vars[total_N-1] == waypoints[-1][0], name="goal_x")
    m.addConstr(y_vars[total_N-1] == waypoints[-1][1], name="goal_y")
    m.addConstr(vx_vars[total_N-1] == goal_vel[0], name="goal_vx")
    m.addConstr(vy_vars[total_N-1] == goal_vel[1], name="goal_vy")
    m.addConstr(ax_vars[total_N-1] == goal_acc[0], name="goal_ax")
    m.addConstr(ay_vars[total_N-1] == goal_acc[1], name="goal_ay")
    
    # # Force the trajectory to hit the intermediate waypoints exactly.
    # for idx, pt in zip(indices[1:-1], waypoints[1:-1]):
    #     m.addConstr(x_vars[idx] == pt[0], name=f"wp_x_{idx}")
    #     m.addConstr(y_vars[idx] == pt[1], name=f"wp_y_{idx}")
    
    # Add state-space dynamics constraints for each interval.
    for i in range(total_N - 1):
        # x dynamics: [x, vx, ax]_i+1 = A_d * [x, vx, ax]_i + B_d * jx_i
        m.addConstr(x_vars[i+1] == A_d[0,0]*x_vars[i] + A_d[0,1]*vx_vars[i] + A_d[0,2]*ax_vars[i] + B_d[0,0]*jx_vars[i],
                    name=f"x_dyn_{i}")
        m.addConstr(vx_vars[i+1] == A_d[1,0]*x_vars[i] + A_d[1,1]*vx_vars[i] + A_d[1,2]*ax_vars[i] + B_d[1,0]*jx_vars[i],
                    name=f"vx_dyn_{i}")
        m.addConstr(ax_vars[i+1] == A_d[2,0]*x_vars[i] + A_d[2,1]*vx_vars[i] + A_d[2,2]*ax_vars[i] + B_d[2,0]*jx_vars[i],
                    name=f"ax_dyn_{i}")
        # y dynamics.
        m.addConstr(y_vars[i+1] == A_d[0,0]*y_vars[i] + A_d[0,1]*vy_vars[i] + A_d[0,2]*ay_vars[i] + B_d[0,0]*jy_vars[i],
                    name=f"y_dyn_{i}")
        m.addConstr(vy_vars[i+1] == A_d[1,0]*y_vars[i] + A_d[1,1]*vy_vars[i] + A_d[1,2]*ay_vars[i] + B_d[1,0]*jy_vars[i],
                    name=f"vy_dyn_{i}")
        m.addConstr(ay_vars[i+1] == A_d[2,0]*y_vars[i] + A_d[2,1]*vy_vars[i] + A_d[2,2]*ay_vars[i] + B_d[2,0]*jy_vars[i],
                    name=f"ay_dyn_{i}")
    
    # ---------------------------
    # Add Bézier control point constraints.
    # For each interval i (from 0 to total_N-2), define the control points for x and y.
    # Based on the cubic polynomial:
    #   x(τ) = d + c τ + b τ^2 + a τ^3,
    # with:
    #   d = x[i],  c = vx[i],  b = 0.5 * ax[i],  a = jx[i]/6.
    # Then the equivalent Bézier control points (for τ in [0, dt]) are:
    #   r0 = d,
    #   r1 = d + (c * dt)/3,
    #   r2 = d + (2 * c * dt)/3 + (ax[i] * dt^2)/6,
    #   r3 = d + c * dt + 0.5 * ax[i] * dt^2 + (jx[i] * dt^3)/6.
    #
    # We do the same for the y dimension.
    #
    # First, create new variables for the control points for each interval.
    r0_x, r1_x, r2_x, r3_x = [], [], [], []
    r0_y, r1_y, r2_y, r3_y = [], [], [], []
    for i in range(total_N - 1):
        r0_x.append(m.addVar(lb=-GRB.INFINITY, name=f"r0_x_{i}"))
        r1_x.append(m.addVar(lb=-GRB.INFINITY, name=f"r1_x_{i}"))
        r2_x.append(m.addVar(lb=-GRB.INFINITY, name=f"r2_x_{i}"))
        r3_x.append(m.addVar(lb=-GRB.INFINITY, name=f"r3_x_{i}"))
        r0_y.append(m.addVar(lb=-GRB.INFINITY, name=f"r0_y_{i}"))
        r1_y.append(m.addVar(lb=-GRB.INFINITY, name=f"r1_y_{i}"))
        r2_y.append(m.addVar(lb=-GRB.INFINITY, name=f"r2_y_{i}"))
        r3_y.append(m.addVar(lb=-GRB.INFINITY, name=f"r3_y_{i}"))
    m.update()
    
    # Now add the definitions for each interval.
    for i in range(total_N - 1):
        # For x
        m.addConstr(r0_x[i] == x_vars[i], name=f"bez_r0_x_{i}")
        m.addConstr(r1_x[i] == x_vars[i] + (vx_vars[i]*dt)/3, name=f"bez_r1_x_{i}")
        m.addConstr(r2_x[i] == x_vars[i] + (2*vx_vars[i]*dt)/3 + (ax_vars[i]*dt**2)/6, name=f"bez_r2_x_{i}")
        m.addConstr(r3_x[i] == x_vars[i] + vx_vars[i]*dt + 0.5*ax_vars[i]*dt**2 + (jx_vars[i]*dt**3)/6, name=f"bez_r3_x_{i}")
        # For y
        m.addConstr(r0_y[i] == y_vars[i], name=f"bez_r0_y_{i}")
        m.addConstr(r1_y[i] == y_vars[i] + (vy_vars[i]*dt)/3, name=f"bez_r1_y_{i}")
        m.addConstr(r2_y[i] == y_vars[i] + (2*vy_vars[i]*dt)/3 + (ay_vars[i]*dt**2)/6, name=f"bez_r2_y_{i}")
        m.addConstr(r3_y[i] == y_vars[i] + vy_vars[i]*dt + 0.5*ay_vars[i]*dt**2 + (jy_vars[i]*dt**3)/6, name=f"bez_r3_y_{i}")
    
    # ---------------------------
    # Add safety (corridor) constraints on the Bézier control points.
    # For each corridor segment (between waypoints), we know the safe region is given by:
    #   A_seg * [r_x, r_y] <= b_seg.
    # For each interval i that lies within the segment, enforce this for all four control points.
    for seg in range(len(indices)-1):
        seg_start = indices[seg]
        seg_end = indices[seg+1]
        A_seg, b_seg = corridors[seg]  # corridor for this segment
        # For each interval within this segment (note: intervals are indexed 0,...,total_N-2)
        for i in range(seg_start, min(seg_end, total_N - 1)):
            for j in range(A_seg.shape[0]):
                m.addConstr(A_seg[j, 0]*r0_x[i] + A_seg[j, 1]*r0_y[i] <= b_seg[j],
                            name=f"bez_corridor_seg{seg}_r0_{i}_{j}")
                m.addConstr(A_seg[j, 0]*r1_x[i] + A_seg[j, 1]*r1_y[i] <= b_seg[j],
                            name=f"bez_corridor_seg{seg}_r1_{i}_{j}")
                m.addConstr(A_seg[j, 0]*r2_x[i] + A_seg[j, 1]*r2_y[i] <= b_seg[j],
                            name=f"bez_corridor_seg{seg}_r2_{i}_{j}")
                m.addConstr(A_seg[j, 0]*r3_x[i] + A_seg[j, 1]*r3_y[i] <= b_seg[j],
                            name=f"bez_corridor_seg{seg}_r3_{i}_{j}")
    

    # Set the objective: minimize sum of squared jerk inputs (to produce a minimum-jerk trajectory).
    obj = gp.QuadExpr()
    for i in range(total_N - 1):
        obj.add(jx_vars[i]*jx_vars[i] + jy_vars[i]*jy_vars[i])
    m.setObjective(obj, GRB.MINIMIZE)
    
    m.optimize()
    
    if m.status == GRB.OPTIMAL:
        traj = [(x_vars[i].X, y_vars[i].X) for i in range(total_N)]
        vel = [(vx_vars[i].X, vy_vars[i].X) for i in range(total_N)]
        acc = [(ax_vars[i].X, ay_vars[i].X) for i in range(total_N)]
        jerks = [(jx_vars[i].X, jy_vars[i].X) for i in range(total_N - 1)]
        # Gather Bézier control points for each interval.
        bezier_pts = []
        for i in range(total_N - 1):
            cp = ((r0_x[i].X, r0_y[i].X),
                  (r1_x[i].X, r1_y[i].X),
                  (r2_x[i].X, r2_y[i].X),
                  (r3_x[i].X, r3_y[i].X))
            bezier_pts.append(cp)
        return traj, vel, acc, jerks, bezier_pts
    else:
        print("No optimal solution found.")
        return None
    
def generate_qp_traj(grid, waypoints, box, total_N, dt, start_vel, start_acc, goal_vel, goal_acc, robot_radius=0):
    
    A_all, b_all = ellipsoidDecomp(waypoints, box, grid)

    corridors = []
    A_shrunk_list = []
    b_shrunk_list = []

    if robot_radius > 0:
        for A, b in zip(A_all, b_all):
            A_shrunk, b_shrunk = shrink_polyhedron(A, b, robot_radius)
            A_shrunk_list.append(A_shrunk)
            b_shrunk_list.append(b_shrunk)
            corridors.append((A_shrunk, b_shrunk))
        polygons = polygons_for_plotting(A_shrunk_list, b_shrunk_list)
    else:
        corridors = [(A, b) for A, b in zip(A_all, b_all)]
        polygons = polygons_for_plotting(A_all, b_all)

    result = solve_qp_trajectory(waypoints, corridors, total_N, dt, start_vel, start_acc, goal_vel, goal_acc)
    if result is None:
        return None
    intervals, vel, acc, jerks, bezier_pts = result

    traj_interp_x = []
    traj_interp_y = []
    for cp in bezier_pts:
        # cp is a tuple: ((r0_x, r0_y), (r1_x, r1_y), (r2_x, r2_y), (r3_x, r3_y))
        curve_x, curve_y = interpolate_bezier(cp, num_samples=30)
        traj_interp_x.extend(curve_x)
        traj_interp_y.extend(curve_y)

    traj = (traj_interp_x, traj_interp_y)

    return traj, polygons, jerks, bezier_pts, intervals
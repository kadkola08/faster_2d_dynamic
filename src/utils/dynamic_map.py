import numpy as np


class DynamicMap:
    """
    A 2D occupancy grid whose obstacles are circles that move and bounce off walls.

    Grid convention: grid[row, col] = grid[y, x].
    Obstacle positions are stored in (x, y) = (col, row) world coordinates.
    """

    def __init__(self, grid_size=400, seed=42):
        self.grid_size = grid_size
        self.rng = np.random.default_rng(seed)

        # Parallel arrays — each row is one obstacle: [cx, cy]
        self.positions  = np.empty((0, 2), dtype=np.float64)
        self.velocities = np.empty((0, 2), dtype=np.float64)
        self.radii      = np.empty((0,),   dtype=np.float64)

        # Cache meshgrid for fast rasterisation
        Y_idx, X_idx = np.mgrid[0:grid_size, 0:grid_size]
        self._X = X_idx.astype(np.float64)   # column = x
        self._Y = Y_idx.astype(np.float64)   # row    = y

    def add_obstacle(self, x, y, radius, vx=0.0, vy=0.0):
        """Add a single circular obstacle."""
        self.positions  = np.vstack([self.positions,  [[x,  y ]]])
        self.velocities = np.vstack([self.velocities, [[vx, vy]]])
        self.radii      = np.append(self.radii, radius)

    def add_random_obstacles(self, n, radius_range=(10, 22),
                              speed_range=(30, 80),
                              keep_clear=None, clear_margin=30):
        """
        Add n randomly placed, randomly moving obstacles.
        keep_clear: list of (x, y) positions that must stay obstacle-free
                    within clear_margin cells of their centre.
        """
        if keep_clear is None:
            keep_clear = []
        r_min, r_max   = radius_range
        sp_min, sp_max = speed_range
        added = 0
        attempts = 0
        while added < n and attempts < 10000:
            attempts += 1
            r  = self.rng.uniform(r_min, r_max)
            cx = self.rng.uniform(r, self.grid_size - r - 1)
            cy = self.rng.uniform(r, self.grid_size - r - 1)
            # Reject if too close to any protected point
            too_close = any(
                np.hypot(cx - px, cy - py) < r + clear_margin
                for px, py in keep_clear
            )
            if too_close:
                continue
            # Random velocity with minimum speed per axis
            vx = self.rng.choice([-1, 1]) * self.rng.uniform(sp_min, sp_max)
            vy = self.rng.choice([-1, 1]) * self.rng.uniform(sp_min, sp_max)
            self.add_obstacle(cx, cy, r, vx, vy)
            added += 1

    def step(self, dt):
        """Advance all obstacles by dt seconds and bounce off walls."""
        self.positions += self.velocities * dt

        g = self.grid_size - 1
        # Bounce x
        hit_lo_x = self.positions[:, 0] - self.radii < 0
        hit_hi_x = self.positions[:, 0] + self.radii > g
        self.velocities[hit_lo_x, 0] =  abs(self.velocities[hit_lo_x, 0])
        self.velocities[hit_hi_x, 0] = -abs(self.velocities[hit_hi_x, 0])
        self.positions[:, 0] = np.clip(
            self.positions[:, 0], self.radii, g - self.radii
        )
        # Bounce y
        hit_lo_y = self.positions[:, 1] - self.radii < 0
        hit_hi_y = self.positions[:, 1] + self.radii > g
        self.velocities[hit_lo_y, 1] =  abs(self.velocities[hit_lo_y, 1])
        self.velocities[hit_hi_y, 1] = -abs(self.velocities[hit_hi_y, 1])
        self.positions[:, 1] = np.clip(
            self.positions[:, 1], self.radii, g - self.radii
        )

    def get_grid(self):
        """
        Return a (grid_size, grid_size) uint8 occupancy grid for the current
        obstacle positions.  Vectorised — no Python loops over pixels.
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)
        for k in range(len(self.radii)):
            cx, cy = self.positions[k]
            r      = self.radii[k]
            dist2  = (self._X - cx) ** 2 + (self._Y - cy) ** 2
            grid[dist2 <= r * r] = 1
        return grid

    def get_snapshot(self):
        """Return a copy of current obstacle state as list of (cx, cy, r)."""
        return [
            (self.positions[k, 0], self.positions[k, 1], self.radii[k])
            for k in range(len(self.radii))
        ]

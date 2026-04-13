import heapq
import numpy as np
import cv2
import matplotlib.pyplot as plt
import heapq
import numpy as np


class AStarPlanner:
    def __init__(self, grid, robot_radius=0):
        """
        grid: a 2D numpy array where grid[i,j] = 1 indicates an occupied cell,
              and grid[i,j] = 0 indicates a free cell.
              Note that grid indexing is (row, col) which corresponds to (y, x).
        robot_radius: the radius (in grid-cell units) to inflate obstacles.
        """
        self.original_grid = grid
        self.robot_radius = robot_radius
        self.grid = self.inflate_grid(grid, robot_radius)
        self.height, self.width = self.grid.shape
        self.motion = self.get_motion_model()

    def inflate_grid(self, grid, robot_radius):
        if robot_radius <= 0:
            return grid.copy()
        kernel_size = int(2 * robot_radius + 1)
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        inflated = cv2.dilate(grid.astype(np.uint8), kernel)
        return inflated

    def plan(self, start, goal):
        """
        start and goal: given as (x, y) coordinates.
        Converts them to (row, col) for planning.
        Returns a path as a list of (x, y) coordinates.
        """
        start = (int(round(start[0])), int(round(start[1])))
        goal  = (int(round(goal[0])), int(round(goal[1])))
        
        # Convert (x, y) to (row, col)
        start_rc = (start[1], start[0])
        goal_rc = (goal[1], goal[0])
        
        open_set = []
        heapq.heappush(open_set, (0, start_rc))
        came_from = {}
        cost_so_far = {start_rc: 0}

        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == goal_rc:
                break

            for dr, dc, move_cost in self.motion:
                nr, nc = current[0] + dr, current[1] + dc

                if not self.in_bounds(nr, nc):
                    continue
                if self.grid[nr, nc] == 1:
                    continue

                new_cost = cost_so_far[current] + move_cost
                if (nr, nc) not in cost_so_far or new_cost < cost_so_far[(nr, nc)]:
                    cost_so_far[(nr, nc)] = new_cost
                    priority = new_cost + self.heuristic((nr, nc), goal_rc)
                    heapq.heappush(open_set, (priority, (nr, nc)))
                    came_from[(nr, nc)] = current

        # Reconstruct path in (row, col) format.
        path_rc = []
        node = goal_rc
        if node not in came_from:
            return None  # No path found.
        while node != start_rc:
            path_rc.append(node)
            node = came_from[node]
        path_rc.append(start_rc)
        path_rc.reverse()
        # Convert (row, col) back to (x, y)
        path_xy = [(col, row) for row, col in path_rc]
        return path_xy

    def heuristic(self, a, b):
        return np.hypot(a[0] - b[0], a[1] - b[1])

    def in_bounds(self, r, c):
        return 0 <= r < self.height and 0 <= c < self.width

    def get_motion_model(self):
        return [
            (1, 0, 1),    # down
            (0, 1, 1),    # right
            (-1, 0, 1),   # up
            (0, -1, 1),   # left
            (-1, -1, np.sqrt(2)),
            (-1, 1, np.sqrt(2)),
            (1, -1, np.sqrt(2)),
            (1, 1, np.sqrt(2)),
        ]


# gridSize = 200
# imgPath = 'data/map.jpg'
# gridPath = 'data/pygrid.txt'
# saveOcGrid(imgPath, gridPath, gridSize)
# grid = loadOcGrid()
# planner = AStarPlanner(grid, robot_radius=5)

# start = (10, 10)
# goal = (150, 190)
# path = planner.plan(start, goal)

# path_plot = path[0:-1:10]

# # Convert path from (row, col) to (x, y)
# x_path, y_path = zip(*path)

# # To visualize
# plt.imshow(grid, cmap='gray_r', origin='lower')
# plt.plot(x_path, y_path, '-r', label="Path")

# path_pltx = [p[0] for p in path_plot]
# path_plty = [p[1] for p in path_plot]
# plt.scatter(path_pltx, path_plty, color='red', label='Path')

# plt.scatter(start[0], start[1], color='green', label='Start')
# plt.scatter(goal[0], goal[1], color='blue', label='Goal')
# plt.title("A* path (X, Y)")
# plt.xlabel("X")
# plt.ylabel("Y")
# plt.legend()
# plt.show()
import numpy as np
import matplotlib.pyplot as plt
import pydecomp as pdc


def halfspace_intersection(A, b, tol=1e-7):
    """
    Given a set of linear constraints:
         A @ x <= b
    where A is (n,2) and b is (n,),
    compute the intersection polygon vertices.
    Returns the vertices ordered counterclockwise.
    """
    n = A.shape[0]
    vertices = []
    # Compute intersections for each pair of constraints
    for i in range(n):
        for j in range(i+1, n):
            M = np.array([A[i], A[j]])
            if abs(np.linalg.det(M)) < tol:
                continue  # lines are parallel, skip
            # Solve for intersection: M x = [b[i], b[j]]
            x = np.linalg.solve(M, np.array([b[i], b[j]]))
            # Check if x satisfies all inequalities
            if np.all(np.dot(A, x) <= b + tol):
                vertices.append(x)
    if not vertices:
        return None
    vertices = np.array(vertices)
    # Order vertices in counterclockwise order using the centroid
    centroid = np.mean(vertices, axis=0)
    angles = np.arctan2(vertices[:, 1] - centroid[1],
                        vertices[:, 0] - centroid[0])
    order = np.argsort(angles)
    return vertices[order]


def ellipsoidDecomp(path, box, grid):
 
    # obstacles = np.load("data/obstacles.npy")
    # print("Obstacles shape:", obstacles.shape)
    obstacles_list = []
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i, j] == 1:
                obstacles_list.append([j, i])
    obstacles = np.array(obstacles_list)

    A_list, b_list = pdc.convex_decomposition_2D(obstacles, path, box) # A_list and b_list are lists of numpy arrays
    
    return A_list, b_list


def polygons_for_plotting(A_list, b_list):
    
    polygons = []
    for A, b in zip(A_list, b_list):
        # Ensure b is a 1D array
        b = np.array(b).flatten()
        # Check A shape; expected shape is (n,2) for 2D constraints.
        A = np.array(A)
        
        if A.shape[1] != 2:
            print("Warning: Expected A to have 2 columns, got shape:", A.shape)
            continue
        poly = halfspace_intersection(A, b)
        polygons.append(poly)

    return polygons
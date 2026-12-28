
# ==========================================
# PathFinder AI
# Intelligent Search Algorithm Visualizer
# ==========================================

import streamlit as st
import numpy as np
import pandas as pd
import heapq
import time
import random

from collections import deque


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PathFinder AI",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #e2e8f0;
    }

    .block-container {
        padding-top: 2rem;
    }

    h1, h2, h3 {
        color: #f8fafc;
    }

    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. GRID GENERATION
# ==========================================

def create_grid(rows, cols, density, start, goal):

    grid = np.zeros((rows, cols), dtype=int)

    for row in range(rows):
        for col in range(cols):

            if random.random() < density:
                grid[row][col] = 1

    grid[start] = 0
    grid[goal] = 0

    return grid


# ==========================================
# 3. FIND VALID NEIGHBOURS
# ==========================================

def get_neighbors(grid, node):

    row, col = node
    rows, cols = grid.shape

    directions = [
        (-1, 0),
        (0, 1),
        (1, 0),
        (0, -1)
    ]

    neighbors = []

    for dr, dc in directions:

        nr = row + dr
        nc = col + dc

        if (
            0 <= nr < rows
            and 0 <= nc < cols
            and grid[nr][nc] == 0
        ):
            neighbors.append((nr, nc))

    return neighbors


# ==========================================
# 4. PATH RECONSTRUCTION
# ==========================================

def reconstruct_path(parent, start, goal):

    if goal not in parent:
        return []

    path = []
    current = goal

    while current is not None:

        path.append(current)
        current = parent[current]

    path.reverse()

    return path


# ==========================================
# 5. BREADTH-FIRST SEARCH
# ==========================================

def bfs(grid, start, goal):

    queue = deque([start])

    visited = []
    discovered = {start}
    parent = {start: None}

    while queue:

        current = queue.popleft()
        visited.append(current)

        if current == goal:
            break

        for neighbor in get_neighbors(grid, current):

            if neighbor not in discovered:

                discovered.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)

    path = reconstruct_path(parent, start, goal)

    return path, visited


# ==========================================
# 6. DEPTH-FIRST SEARCH
# ==========================================

def dfs(grid, start, goal):

    stack = [start]

    visited = []
    discovered = {start}
    parent = {start: None}

    while stack:

        current = stack.pop()
        visited.append(current)

        if current == goal:
            break

        for neighbor in get_neighbors(grid, current):

            if neighbor not in discovered:

                discovered.add(neighbor)
                parent[neighbor] = current
                stack.append(neighbor)

    path = reconstruct_path(parent, start, goal)

    return path, visited


# ==========================================
# 7. DIJKSTRA'S ALGORITHM
# ==========================================

def dijkstra(grid, start, goal):

    priority_queue = [(0, start)]

    distances = {start: 0}
    parent = {start: None}
    visited = []

    while priority_queue:

        cost, current = heapq.heappop(
            priority_queue
        )

        if cost > distances[current]:
            continue

        visited.append(current)

        if current == goal:
            break

        for neighbor in get_neighbors(grid, current):

            new_cost = cost + 1

            if new_cost < distances.get(
                neighbor, float("inf")
            ):

                distances[neighbor] = new_cost
                parent[neighbor] = current

                heapq.heappush(
                    priority_queue,
                    (new_cost, neighbor)
                )

    path = reconstruct_path(parent, start, goal)

    return path, visited


# ==========================================
# 8. MANHATTAN DISTANCE HEURISTIC
# ==========================================

def heuristic(node, goal):

    return (
        abs(node[0] - goal[0])
        + abs(node[1] - goal[1])
    )


# ==========================================
# 9. A* SEARCH ALGORITHM
# ==========================================

def astar(grid, start, goal):

    priority_queue = [
        (heuristic(start, goal), 0, start)
    ]

    g_score = {start: 0}
    parent = {start: None}
    visited = []

    while priority_queue:

        _, cost, current = heapq.heappop(
            priority_queue
        )

        if cost > g_score[current]:
            continue

        visited.append(current)

        if current == goal:
            break

        for neighbor in get_neighbors(grid, current):

            tentative_g = cost + 1

            if tentative_g < g_score.get(
                neighbor, float("inf")
            ):

                g_score[neighbor] = tentative_g
                parent[neighbor] = current

                f_score = (
                    tentative_g
                    + heuristic(neighbor, goal)
                )

                heapq.heappush(
                    priority_queue,
                    (f_score, tentative_g, neighbor)
                )

    path = reconstruct_path(parent, start, goal)

    return path, visited


# ==========================================
# 10. ALGORITHM EXECUTION
# ==========================================

algorithms = {
    "Breadth-First Search (BFS)": bfs,
    "Depth-First Search (DFS)": dfs,
    "Dijkstra's Algorithm": dijkstra,
    "A* Search": astar
}


def run_algorithm(name, grid, start, goal):

    start_time = time.perf_counter()

    path, visited = algorithms[name](
        grid, start, goal
    )

    end_time = time.perf_counter()

    execution_time = (
        end_time - start_time
    ) * 1000

    return path, visited, execution_time


# ==========================================
# 11. GRID VISUALIZATION
# ==========================================

def display_grid(grid, start, goal,
                 path=None, visited=None):

    path = set(path or [])
    visited = set(visited or [])

    rows, cols = grid.shape

    colors = {
        "empty": "#1e293b",
        "wall": "#64748b",
        "start": "#3b82f6",
        "goal": "#ef4444",
        "visited": "#0e7490",
        "path": "#22c55e"
    }

    html = f"""
    <div style="
        display: grid;
        grid-template-columns:
            repeat({cols}, minmax(0, 1fr));
        gap: 3px;
        background: #111827;
        padding: 12px;
        border-radius: 12px;
        max-width: 850px;
    ">
    """

    for row in range(rows):
        for col in range(cols):

            node = (row, col)

            if node == start:
                color = colors["start"]

            elif node == goal:
                color = colors["goal"]

            elif grid[row][col] == 1:
                color = colors["wall"]

            elif node in path:
                color = colors["path"]

            elif node in visited:
                color = colors["visited"]

            else:
                color = colors["empty"]

            html += (
                f'<div title="Row {row}, Column {col}" '
                f'style="background:{color};'
                'aspect-ratio:1;'
                'border-radius:3px;"></div>'
            )

    html += "</div>"

    st.markdown(html, unsafe_allow_html=True)


# ==========================================
# 12. SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("Configuration")

rows = st.sidebar.slider(
    "Grid Rows", 5, 30, 12
)

cols = st.sidebar.slider(
    "Grid Columns", 5, 30, 16
)

density = st.sidebar.slider(
    "Obstacle Density (%)",
    0, 45, 20
) / 100

algorithm = st.sidebar.selectbox(
    "Search Algorithm",
    list(algorithms.keys())
)

st.sidebar.divider()

st.sidebar.subheader("Start Position")

start_row = st.sidebar.number_input(
    "Start Row", 0, rows - 1, 0
)

start_col = st.sidebar.number_input(
    "Start Column", 0, cols - 1, 0
)

st.sidebar.subheader("Goal Position")

goal_row = st.sidebar.number_input(
    "Goal Row", 0, rows - 1, rows - 1
)

goal_col = st.sidebar.number_input(
    "Goal Column", 0, cols - 1, cols - 1
)

start = (start_row, start_col)
goal = (goal_row, goal_col)


# ==========================================
# 13. SESSION STATE
# ==========================================

configuration = (
    rows, cols, density, start, goal
)

if (
    "grid" not in st.session_state
    or st.session_state.get("config")
    != configuration
):

    st.session_state.grid = create_grid(
        rows, cols, density, start, goal
    )

    st.session_state.config = configuration
    st.session_state.result = None
    st.session_state.comparison = None

if st.sidebar.button(
    "Generate New Grid",
    use_container_width=True
):

    st.session_state.grid = create_grid(
        rows, cols, density, start, goal
    )

    st.session_state.result = None
    st.session_state.comparison = None

if st.sidebar.button(
    "Clear Obstacles",
    use_container_width=True
):

    st.session_state.grid = np.zeros(
        (rows, cols), dtype=int
    )

    st.session_state.result = None
    st.session_state.comparison = None

grid = st.session_state.grid


# ==========================================
# 14. MANUAL OBSTACLE EDITOR
# ==========================================

with st.sidebar.expander("Edit Obstacles"):

    wall_row = st.number_input(
        "Obstacle Row", 0, rows - 1, 0
    )

    wall_col = st.number_input(
        "Obstacle Column", 0, cols - 1, 0
    )

    if st.button("Toggle Obstacle"):

        position = (wall_row, wall_col)

        if position not in [start, goal]:

            grid[position] = 1 - grid[position]

            st.session_state.result = None
            st.session_state.comparison = None

        else:

            st.warning(
                "Cannot block start or goal."
            )


# ==========================================
# 15. MAIN USER INTERFACE
# ==========================================

st.title("PathFinder AI")

st.caption(
    "Intelligent Search Algorithm Visualizer"
)

st.write(
    "Explore, visualize and compare classical "
    "artificial intelligence search algorithms."
)

st.divider()

if start == goal:

    st.warning(
        "Start and goal positions are identical."
    )

col1, col2, col3 = st.columns(3)

with col1:

    find_path = st.button(
        "Find Path",
        type="primary",
        use_container_width=True
    )

with col2:

    compare = st.button(
        "Compare Algorithms",
        use_container_width=True
    )

with col3:

    reset = st.button(
        "Reset Visualization",
        use_container_width=True
    )

if reset:

    st.session_state.result = None
    st.session_state.comparison = None


# ==========================================
# 16. FIND PATH
# ==========================================

if find_path:

    path, visited, execution_time = run_algorithm(
        algorithm, grid, start, goal
    )

    st.session_state.result = {
        "algorithm": algorithm,
        "path": path,
        "visited": visited,
        "time": execution_time
    }


# ==========================================
# 17. DISPLAY RESULTS
# ==========================================

result = st.session_state.result

if result:

    path = result["path"]
    visited = result["visited"]

    st.subheader(result["algorithm"])

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Status",
        "Found" if path else "Not Found"
    )

    m2.metric(
        "Path Length",
        len(path) - 1 if path else "N/A"
    )

    m3.metric(
        "Nodes Visited",
        len(visited)
    )

    m4.metric(
        "Execution Time",
        f'{result["time"]:.3f} ms'
    )

    display_grid(
        grid, start, goal, path, visited
    )

    if path:

        st.success("Path successfully found.")

        with st.expander("View Path Coordinates"):
            st.write(path)

    else:

        st.error("No available path to the goal.")

else:

    display_grid(grid, start, goal)


# ==========================================
# 18. GRID LEGEND
# ==========================================

st.markdown("""
<div style="
    display:flex;
    gap:18px;
    flex-wrap:wrap;
    margin:15px 0;
">
    <span style="color:#3b82f6">■ Start</span>
    <span style="color:#ef4444">■ Goal</span>
    <span style="color:#64748b">■ Obstacle</span>
    <span style="color:#0e7490">■ Visited</span>
    <span style="color:#22c55e">■ Final Path</span>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 19. ALGORITHM COMPARISON
# ==========================================

if compare:

    comparison = []

    for name in algorithms:

        path, visited, execution_time = (
            run_algorithm(name, grid, start, goal)
        )

        comparison.append({
            "Algorithm": name,
            "Path Found": "Yes" if path else "No",
            "Path Length": (
                len(path) - 1 if path else None
            ),
            "Nodes Visited": len(visited),
            "Time (ms)": round(execution_time, 4)
        })

    st.session_state.comparison = comparison

if st.session_state.comparison is not None:

    st.divider()
    st.subheader("Algorithm Performance Comparison")

    df = pd.DataFrame(
        st.session_state.comparison
    )

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        st.write("Nodes Visited")

        st.bar_chart(
            df.set_index("Algorithm")[
                "Nodes Visited"
            ]
        )

    with chart2:

        st.write("Execution Time (ms)")

        st.bar_chart(
            df.set_index("Algorithm")[
                "Time (ms)"
            ]
        )

    st.download_button(
        "Download Comparison CSV",
        df.to_csv(index=False),
        file_name="algorithm_comparison.csv",
        mime="text/csv"
    )


# ==========================================
# 20. ALGORITHM INFORMATION
# ==========================================

st.divider()

with st.expander("About the Search Algorithms"):

    st.markdown("""
    ### Breadth-First Search (BFS)

    Explores nodes level by level using a queue.
    Guarantees the shortest path in an unweighted
    graph.

    ### Depth-First Search (DFS)

    Explores a branch deeply using a stack.
    Does not guarantee the shortest path.

    ### Dijkstra's Algorithm

    Explores nodes based on accumulated path cost.
    Guarantees the shortest path for non-negative
    edge weights.

    ### A* Search

    Combines accumulated cost with an estimated
    distance to the goal.

    Formula: f(n) = g(n) + h(n)

    Uses Manhattan distance as its heuristic
    in this application.
    """)

st.divider()

st.caption(
    "PathFinder AI | Python • Streamlit • "
    "Artificial Intelligence"
)

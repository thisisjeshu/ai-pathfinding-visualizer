## Live Demo

[Launch PathFinder AI](https://pathfinder-ai-jeshu.streamlit.app/)
# PathFinder AI

An interactive artificial intelligence pathfinding visualizer that implements and compares classical search algorithms using Python and Streamlit.

## Overview

PathFinder AI demonstrates how intelligent search algorithms navigate a two-dimensional environment, avoid obstacles and find paths between configurable start and destination points.

## Features

- Breadth-First Search (BFS)
- Depth-First Search (DFS)
- Dijkstra's Algorithm
- A* Search with Manhattan distance
- Configurable grid dimensions
- Random obstacle generation
- Manual obstacle editing
- Custom start and destination points
- Search space and path visualization
- Algorithm performance comparison
- Execution time measurement
- CSV performance report export

## Technology Stack

- Python
- Streamlit
- NumPy
- Pandas
- Git and GitHub

## Algorithms

| Algorithm | Technique | Shortest Path |
|---|---|---|
| BFS | Queue | Yes |
| DFS | Stack | Not guaranteed |
| Dijkstra | Priority Queue | Yes |
| A* | Heuristic Search | Yes |

Shortest-path guarantees apply to the movement rules used in this application.

## Project Structure

    ai-pathfinding-visualizer/
    ├── app.py
    ├── requirements.txt
    ├── README.md
    └── .gitignore

## Installation

Clone the repository:

    git clone https://github.com/thisisjeshu/ai-pathfinding-visualizer.git

Navigate to the project:

    cd ai-pathfinding-visualizer

Install dependencies:

    pip install -r requirements.txt

Run the application:

    python -m streamlit run app.py

## Performance Metrics

The application compares algorithms based on:

- Path availability
- Path length
- Number of visited nodes
- Execution time

## Limitations

- Movement is restricted to four directions.
- All movement costs are equal.
- Visualization displays the completed search.
- Random obstacles may produce unreachable destinations.

## Future Enhancements

- Real-time search animation
- Click-based obstacle editing
- Weighted terrain
- Bidirectional search
- Advanced maze generation

## Author

Kolla Jeshurun

BCA | Aspiring AI Engineer

GitHub: https://github.com/thisisjeshu


## Application Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Pathfinding Visualization
![Pathfinding](screenshots/pathfinding.png)

### Algorithm Comparison
![Comparison](screenshots/comparison.png)


## Application Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Pathfinding Visualization
![Pathfinding](screenshots/pathfinding.png)

### Algorithm Performance Comparison
![Comparison](screenshots/comparison.png)


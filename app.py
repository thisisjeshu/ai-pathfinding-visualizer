"""PathFinder AI 2.0 — single-file Python + Streamlit algorithm laboratory.

Run: python -m streamlit run app.py
Install: python -m pip install streamlit==1.54.0
Python owns the search algorithms. The browser owns the interactive board and
playback of the ordered search trace returned by Python.
"""
from collections import deque
from heapq import heappop, heappush
from time import perf_counter_ns

ALGORITHMS = ("astar", "dijkstra", "bfs", "dfs")


def neighbors(node, rows, cols, terrain):
    """Adjacent traversable cells (4-directional movement)."""
    r, c = divmod(node, cols)
    for nr, nc in ((r, c+1), (r+1, c), (r, c-1), (r-1, c)):
        if 0 <= nr < rows and 0 <= nc < cols:
            nxt = nr * cols + nc
            if terrain[nxt] > 0:
                yield nxt


def heuristic(node, goal, cols):
    r, c = divmod(node, cols)
    gr, gc = divmod(goal, cols)
    return abs(r-gr) + abs(c-gc)


def search(algorithm, rows, cols, terrain, start, goal):
    """Return ordered expanded nodes, the reconstructed path and real metrics."""
    begin = perf_counter_ns()
    visited = []
    parent = {start: None}
    if algorithm in ("bfs", "dfs"):
        frontier = deque([start])
        while frontier:
            node = frontier.popleft() if algorithm == "bfs" else frontier.pop()
            visited.append(node)
            if node == goal:
                break
            for nxt in neighbors(node, rows, cols, terrain):
                if nxt not in parent:
                    parent[nxt] = node
                    frontier.append(nxt)
    elif algorithm in ("astar", "dijkstra"):
        # Tuple tie-break prefers nodes closer to the goal when A* scores tie.
        h = heuristic(start, goal, cols) if algorithm == "astar" else 0
        frontier = [(h, h, 0, start)]
        costs = {start: 0}
        settled = set()
        while frontier:
            _, _, cost, node = heappop(frontier)
            if cost != costs[node] or node in settled:
                continue
            settled.add(node)
            visited.append(node)
            if node == goal:
                break
            for nxt in neighbors(node, rows, cols, terrain):
                new_cost = cost + terrain[nxt]
                if new_cost < costs.get(nxt, float("inf")):
                    costs[nxt] = new_cost
                    parent[nxt] = node
                    h = heuristic(nxt, goal, cols) if algorithm == "astar" else 0
                    heappush(frontier, (new_cost+h, h, new_cost, nxt))
    else:
        raise ValueError("Unknown search algorithm.")
    path = []
    if visited and visited[-1] == goal:
        node = goal
        while node is not None:
            path.append(node)
            node = parent[node]
        path.reverse()
    elapsed = (perf_counter_ns() - begin) / 1_000_000
    return {
        "algorithm": algorithm,
        "visited": visited,
        "path": path,
        "steps": len(path)-1 if path else None,
        "cost": sum(terrain[i] for i in path[1:]) if path else None,
        "ms": round(elapsed, 4),
    }


def process_request(req):
    """Validate browser input before executing the Python search."""
    if not isinstance(req, dict):
        raise ValueError("Invalid request.")
    rows, cols = req.get("rows"), req.get("cols")
    if type(rows) is not int or type(cols) is not int or not (5 <= rows <= 35 and 5 <= cols <= 45):
        raise ValueError("Unsupported grid size.")
    terrain = req.get("terrain")
    if not isinstance(terrain, list) or len(terrain) != rows*cols or any(type(v) is not int or v not in (0, 1, 5) for v in terrain):
        raise ValueError("Invalid terrain.")
    start, goal = req.get("start"), req.get("goal")
    if any(type(v) is not int or not 0 <= v < rows*cols for v in (start, goal)):
        raise ValueError("Invalid endpoints.")
    if start == goal or terrain[start] != 1 or terrain[goal] != 1:
        raise ValueError("Start and goal must be distinct, clear cells.")
    algorithm = req.get("algorithm")
    if algorithm not in ALGORITHMS:
        raise ValueError("Invalid algorithm.")
    run_all = req.get("mode") == "compare"
    names = ALGORITHMS if run_all else (algorithm,)
    return {
        "id": req.get("id"),
        "mode": "compare" if run_all else "run",
        "algorithm": algorithm,
        "board": {"rows": rows, "cols": cols, "terrain": terrain, "start": start, "goal": goal},
        "results": [search(name, rows, cols, terrain, start, goal) for name in names],
    }


# Entire user interface is custom HTML/CSS/JavaScript (no native widgets).
HTML = r"""
<div id="studio" class="studio" data-theme="dark">
  <header class="topbar">
    <div class="brand"><span class="brand-icon" data-icon="route"></span><div><strong>PathFinder<span> AI</span></strong><small>Search algorithm studio</small></div></div>
    <nav aria-label="Application navigation"><button class="nav-active" id="workspaceNav">Workspace</button><button id="analyticsNav">Analytics</button><button id="guideNav">Guide</button></nav>
    <div class="top-actions"><label class="theme-label" for="theme" data-icon="sun"></label><select id="theme" aria-label="Color theme"><option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option></select><a class="icon-btn github" href="https://github.com/thisisjeshu/ai-pathfinding-visualizer" target="_blank" rel="noopener noreferrer" title="GitHub repository" aria-label="GitHub repository" data-icon="github"></a></div>
  </header>
  <main>
    <section class="intro" id="workspace">
      <div><h1>Pathfinding workspace</h1><p>Build an environment. Explore a search strategy. Discover the route.</p></div>
      <div class="intro-meta"><span class="chip" data-icon="cpu"> Python search engine</span><span class="chip" id="boardSize">18 × 30 grid</span></div>
    </section>
    <div class="layout">
      <aside class="panel controls" aria-label="Simulation configuration">
        <div class="panel-title"><div><h2>Simulation</h2><p>Configure your search</p></div><span data-icon="sliders" class="muted-icon"></span></div>
        <label class="field-label" for="algorithm">Search algorithm</label>
        <select id="algorithm"><option value="astar">A* Search</option><option value="dijkstra">Dijkstra</option><option value="bfs">Breadth-first search</option><option value="dfs">Depth-first search</option></select>
        <div class="algorithm-info"><span id="algoTag" class="pill">Heuristic</span><p id="algoDesc"></p></div>
        <div class="separator"></div>
        <label class="field-label" for="preset">Environment</label>
        <select id="preset"><option value="demo">Studio example</option><option value="empty">Empty grid</option><option value="random">Random obstacles</option><option value="maze">Recursive maze</option><option value="weighted">Weighted terrain</option></select>
        <label class="field-label" for="size">Grid size</label>
        <select id="size"><option value="12,20">Compact · 12 × 20</option><option value="18,30" selected>Standard · 18 × 30</option><option value="25,40">Large · 25 × 40</option></select>
        <label class="field-label range-label" for="density">Random density <output id="densityValue">24%</output></label><input type="range" id="density" min="0" max="45" value="24" step="1">
        <button id="generate" class="button secondary full" data-icon="shuffle"> Generate environment</button>
        <div class="separator"></div>
        <label class="field-label range-label" for="speed">Animation speed <output id="speedValue">1×</output></label>
        <select id="speed"><option value="0.25">0.25× · Slow</option><option value="0.5">0.5×</option><option value="1" selected>1× · Normal</option><option value="2">2×</option><option value="4">4×</option><option value="10">10× · Fast</option><option value="instant">Instant result</option></select>
        <label class="check-label"><input type="checkbox" id="reduced"> Reduce motion</label>
        <button id="run" class="button primary full" data-icon="play"> Visualize search</button>
        <button id="compare" class="button secondary full" data-icon="chart"> Compare all algorithms</button>
      </aside>
      <section class="workspace-stack">
        <div class="metrics">
          <article class="metric"><div>Path length <span data-icon="route"></span></div><strong id="metricSteps">—</strong><small>Grid steps</small></article>
          <article class="metric"><div>Nodes explored <span data-icon="layers"></span></div><strong id="metricNodes">0</strong><small id="nodesSub">Waiting for search</small></article>
          <article class="metric"><div>Travel cost <span data-icon="weight"></span></div><strong id="metricCost">—</strong><small>Terrain-weighted cost</small></article>
          <article class="metric"><div>Execution <span data-icon="clock"></span></div><strong id="metricTime">—</strong><small>Python compute time · ms</small></article>
        </div>
        <section class="panel canvas-panel" id="canvasPanel">
          <div class="canvas-header"><div><div class="heading-line"><h2>Search canvas</h2><span class="status-pill" id="statusBadge"><i></i><span>Ready</span></span></div><p id="canvasHint">Draw obstacles or drag the start and goal markers.</p></div><button class="icon-btn" id="fullscreen" title="Fullscreen canvas" aria-label="Fullscreen canvas" data-icon="expand"></button></div>
          <div class="toolstrip" role="toolbar" aria-label="Grid editing tools">
            <div class="tools"><button class="tool active" data-tool="wall" data-icon="wall" aria-pressed="true"> Wall</button><button class="tool" data-tool="erase" data-icon="erase" aria-pressed="false"> Erase</button><button class="tool" data-tool="weight" data-icon="weight" aria-pressed="false"> Weight</button><button class="tool" data-tool="start" data-icon="start" aria-pressed="false"> Start</button><button class="tool" data-tool="goal" data-icon="goal" aria-pressed="false"> Goal</button></div>
            <button class="quiet" id="clearBoard" data-icon="trash"> Clear board</button>
          </div>
          <div class="playback">
            <div class="playback-controls"><button class="icon-btn" id="replay" title="Replay" aria-label="Replay" data-icon="replay" disabled></button><button class="button primary play-toggle" id="playPause" disabled data-icon="play"> Play</button><button class="icon-btn" id="step" title="Advance one frame" aria-label="Advance one frame" data-icon="step" disabled></button><button class="quiet" id="resetSearch" data-icon="reset"> Reset search</button></div>
            <div class="timeline"><div><span id="phase" role="status" aria-live="polite">Ready to search</span><span id="percent">0%</span></div><div class="progress-track"><div id="progress"></div></div></div>
          </div>
          <div class="canvas-shell" id="canvasShell"><canvas id="board" tabindex="0" aria-label="Interactive pathfinding grid. Use arrow keys to select a cell and Space to apply the selected tool."></canvas><span class="coord" id="coord">ROW — · COL —</span></div>
          <div class="legend"><span><i class="legend-start"></i> Start</span><span><i class="legend-goal"></i> Goal</span><span><i class="legend-wall"></i> Wall</span><span><i class="legend-weight"></i> Weight ×5</span><span><i class="legend-explored"></i> Explored</span><span><i class="legend-path"></i> Final route</span></div>
        </section>
      </section>
    </div>
    <section class="panel analytics" id="analytics">
      <div class="section-header"><div><h2>Algorithm comparison</h2><p>Evaluate the same environment using four search strategies.</p></div><button class="button secondary" id="export" disabled data-icon="download"> Export CSV</button></div>
      <div id="compareEmpty" class="empty"><span data-icon="chart"></span><strong>No comparison yet</strong><p>Use Compare all algorithms to measure path length, weighted cost, explored nodes and compute time.</p></div>
      <div id="compareResults" hidden>
        <div class="comparison-grid" id="comparisonCards"></div>
        <div class="chart-area"><div><h3>Nodes explored</h3><p>Fewer expanded cells can mean a more focused search.</p><div id="nodeBars" class="bars"></div></div><div><h3>Travel cost</h3><p>Lower cost is preferable on weighted terrain.</p><div id="costBars" class="bars"></div></div></div>
        <div class="table-wrap"><table><thead><tr><th>Algorithm</th><th>Result</th><th>Steps</th><th>Cost</th><th>Explored</th><th>Time (ms)</th><th>Playback</th></tr></thead><tbody id="comparisonRows"></tbody></table></div>
        <p class="footnote">Times are single-run Python measurements, not stable benchmarks. BFS finds minimum steps, but may not minimize weighted cost. DFS does not guarantee an optimal path.</p>
      </div>
    </section>
    <section class="panel guide" id="guide"><div class="section-header"><div><h2>Search strategies</h2><p>Four algorithms, four ways to explore the same map.</p></div></div><div class="guide-grid"><article><span class="guide-icon" data-icon="spark"></span><h3>A* Search</h3><p>Combines accumulated travel cost with Manhattan distance. Finds the minimum cost route on this grid.</p><code>f(n) = g(n) + h(n)</code></article><article><span class="guide-icon" data-icon="route"></span><h3>Dijkstra</h3><p>Expands the least costly frontier node. Finds the minimum cost route for positive terrain costs.</p><code>priority = g(n)</code></article><article><span class="guide-icon" data-icon="layers"></span><h3>Breadth-first</h3><p>Explores outward in layers using a queue. Finds the fewest steps, not necessarily the lowest cost.</p><code>FIFO queue</code></article><article><span class="guide-icon" data-icon="branch"></span><h3>Depth-first</h3><p>Explores deep branches using a stack. Can reach the goal quickly but may take a longer path.</p><code>LIFO stack</code></article></div></section>
    <footer><span>PathFinder AI <strong>2.0</strong> · Built with Python &amp; Streamlit</span><a href="https://github.com/thisisjeshu/ai-pathfinding-visualizer" target="_blank" rel="noopener noreferrer">View source <span data-icon="external"></span></a></footer>
  </main>
</div>
"""

CSS = r"""
:host{display:block}
.studio{--bg:#0b101b;--surface:#111927;--surface2:#172233;--surface3:#1c2a3d;--fg:#e9eef9;--muted:#9baac0;--faint:#70829c;--line:#27364d;--accent:#8178ff;--accent-fill:#6658e8;--accent-soft:#26234f;--route:#39d6aa;--start:#17bda0;--goal:#f46b83;--wall:#53657d;--weight:#b98a47;--weight-bg:#3b3024;--explored:#24466a;--cell:#111d2c;--gridline:#26364b;--shadow:0 12px 32px #0002;color:var(--fg);background:var(--bg);font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;min-height:100vh;font-size:14px;line-height:1.5;color-scheme:dark;transition:background .18s,color .18s}
.studio[data-theme=light]{--bg:#f4f6fb;--surface:#fff;--surface2:#f5f7fb;--surface3:#ebeff6;--fg:#18243a;--muted:#52637d;--faint:#75849a;--line:#dde4ef;--accent:#5147cf;--accent-fill:#5649d8;--accent-soft:#edeaff;--route:#008c70;--start:#078d77;--goal:#dc4767;--wall:#65748b;--weight:#a76c22;--weight-bg:#f9ebd0;--explored:#c9def9;--cell:#fff;--gridline:#e1e9f2;--shadow:0 8px 28px #25395e0b;color-scheme:light}
.studio *{box-sizing:border-box}
.studio button,.studio select,.studio input{font:inherit}
.studio a{color:inherit;text-decoration:none}.studio button{cursor:pointer}.studio button:disabled{opacity:.45;cursor:not-allowed}.studio button:focus-visible,.studio select:focus-visible,.studio input:focus-visible,.studio a:focus-visible,.studio canvas:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.studio button,.studio select,.studio .icon-btn{transition:background .18s,border-color .18s,transform .18s,box-shadow .18s;color:var(--fg)}
.studio button:not(:disabled):active{transform:translateY(1px)}
.studio svg{width:17px;height:17px;flex-shrink:0;vertical-align:middle}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:24px;padding:0 32px;min-height:76px;border-bottom:1px solid var(--line);background:var(--surface)}
.brand,.top-actions,.brand>div{display:flex;align-items:center;gap:12px}.brand>div{display:block}.brand-icon{width:40px;height:40px;border-radius:12px;display:grid;place-items:center;background:linear-gradient(135deg,#897dff,#5443dc);color:#fff;box-shadow:0 5px 14px #5d4de43d}.brand-icon svg{width:24px;height:24px}
.brand strong{font-size:19px;letter-spacing:-.6px;display:block;line-height:1.18}.brand strong span{color:var(--accent)}.brand small{font-size:11px;color:var(--muted);display:block;margin-top:4px}
.topbar nav{display:flex;align-self:stretch;gap:19px}.topbar nav button{background:transparent;border:0;border-bottom:2px solid transparent;color:var(--muted);padding:0 7px;font-weight:600;font-size:13px}.topbar nav button:hover,.topbar nav .nav-active{color:var(--accent);border-bottom-color:var(--accent)}
.top-actions{gap:9px}.theme-label{color:var(--muted)}.top-actions select{width:auto;min-width:100px}
.studio main{max-width:1530px;margin:0 auto;padding:30px 32px 16px}
.intro{display:flex;align-items:flex-end;justify-content:space-between;gap:12px;margin-bottom:24px}.eyebrow{letter-spacing:1.3px;font-size:10px;font-weight:750;color:var(--muted);display:flex;gap:8px;align-items:center;margin-bottom:8px}.live-dot{width:7px;height:7px;border-radius:50%;background:var(--route);box-shadow:0 0 0 4px color-mix(in srgb,var(--route) 15%,transparent)}.studio h1,.studio h2,.studio h3,.studio p{margin:0;padding:0;color:inherit}.studio h1{font-size:clamp(24px,3.5vw,34px);line-height:1.14;letter-spacing:-1.1px;font-weight:750}.intro p{color:var(--muted);margin-top:8px;font-size:14px}.intro-meta{display:flex;gap:7px;flex-wrap:wrap;justify-content:end}.chip{display:inline-flex;gap:6px;align-items:center;border:1px solid var(--line);background:var(--surface);padding:6px 10px;border-radius:7px;font-size:11px;color:var(--muted);white-space:nowrap}
.layout{display:grid;grid-template-columns:258px minmax(0,1fr);gap:18px;align-items:start}.panel,.metric{border:1px solid var(--line);background:var(--surface);border-radius:14px;box-shadow:var(--shadow)}.controls{padding:19px;display:flex;flex-direction:column;gap:9px}.panel-title,.section-header,.canvas-header{display:flex;align-items:flex-start;justify-content:space-between;gap:12px}.panel-title{margin-bottom:8px}.studio h2{font-size:17px;font-weight:700;letter-spacing:-.3px}.studio h3{font-size:13px;font-weight:700}.panel-title p,.section-header p,.canvas-header p{color:var(--muted);font-size:12px;margin-top:4px}.muted-icon{color:var(--faint)}
.field-label{font-size:11px;font-weight:700;letter-spacing:.1px;color:var(--muted);margin-top:5px}.range-label{display:flex;justify-content:space-between}.range-label output{color:var(--accent);font-weight:700}
.studio select{width:100%;padding:10px 11px;min-height:40px;border:1px solid var(--line);border-radius:8px;background:var(--surface2);font-size:12px;font-weight:550;outline:none}.studio select:hover{border-color:var(--accent)}.studio input[type=range]{width:100%;accent-color:var(--accent);margin:1px 0 6px}.check-label{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted);padding:4px 0 8px}.check-label input{accent-color:var(--accent)}
.algorithm-info{background:var(--surface2);border:1px solid var(--line);border-radius:9px;padding:10px}.algorithm-info p{font-size:11px;color:var(--muted);margin-top:7px;line-height:1.55}.pill{display:inline-flex;padding:3px 7px;border-radius:5px;background:var(--accent-soft);color:var(--accent);font-size:10px;font-weight:750}.separator{height:1px;background:var(--line);margin:5px 0}
.button,.icon-btn,.quiet,.tool{display:inline-flex;align-items:center;justify-content:center;gap:7px;border:1px solid transparent;border-radius:8px;white-space:nowrap;font-size:12px!important;font-weight:650;padding:10px 12px;line-height:1.2;min-height:38px}.button.primary{background:var(--accent-fill);color:white;border-color:var(--accent-fill);box-shadow:0 4px 12px #5d4de32c}.button.primary:not(:disabled):hover{filter:brightness(1.12);box-shadow:0 5px 18px #5d4de34d}.button.secondary,.icon-btn{background:var(--surface2);border-color:var(--line)}.button.secondary:not(:disabled):hover,.icon-btn:not(:disabled):hover{background:var(--surface3);border-color:var(--accent)}.full{width:100%}.icon-btn{width:38px;padding:0;flex-shrink:0}.quiet{background:transparent;color:var(--muted)!important;border:0;padding:8px}.quiet:hover{color:var(--fg)!important;background:var(--surface2)}
.workspace-stack{min-width:0;display:grid;gap:14px}.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:11px}.metric{padding:14px 15px;min-width:0;transition:background .18s}.metric>div{font-size:11px;color:var(--muted);display:flex;align-items:center;justify-content:space-between;gap:4px;font-weight:650}.metric>div svg{color:var(--faint);width:15px;height:15px}.metric strong{display:block;font-size:clamp(20px,2.4vw,30px);font-weight:740;letter-spacing:-.8px;margin-top:5px;font-variant-numeric:tabular-nums;line-height:1.25}.metric small{font-size:10px;color:var(--muted);display:block;overflow-wrap:anywhere;margin-top:4px}
.canvas-panel{padding:17px;min-width:0}.heading-line{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.status-pill{padding:4px 7px;border-radius:6px;background:var(--surface2);color:var(--muted);display:inline-flex;align-items:center;gap:5px;font-size:10px;font-weight:650}.status-pill i{width:6px;height:6px;border-radius:50%;background:var(--faint)}.status-pill.running i{background:var(--accent);animation:pulse 1.3s infinite}.status-pill.success i{background:var(--route)}.status-pill.failure i{background:var(--goal)}@keyframes pulse{50%{opacity:.35;transform:scale(1.5)}}
.toolstrip{display:flex;justify-content:space-between;align-items:center;gap:6px;margin:17px 0 10px;flex-wrap:wrap}.tools{display:flex;align-items:center;gap:5px;flex-wrap:wrap}.tool{background:transparent;color:var(--muted)!important;padding:8px 10px;min-height:34px;border-color:transparent}.tool:hover{background:var(--surface2)}.tool.active{background:var(--accent-soft);border-color:color-mix(in srgb,var(--accent) 35%,var(--line));color:var(--accent)!important}
.canvas-shell{position:relative;border-radius:9px;border:1px solid var(--line);overflow:hidden;background:var(--cell);width:100%}.canvas-shell canvas{display:block;width:100%;height:auto;touch-action:none;cursor:crosshair;outline-offset:-3px}.coord{position:absolute;right:8px;bottom:7px;border-radius:4px;background:var(--surface);border:1px solid var(--line);color:var(--muted);padding:3px 6px;font-size:9px;letter-spacing:.4px;pointer-events:none;font-variant-numeric:tabular-nums}.legend{display:flex;align-items:center;gap:13px;flex-wrap:wrap;color:var(--muted);font-size:10px;padding:11px 0 14px}.legend span{display:flex;align-items:center;gap:5px}.legend i{width:10px;height:10px;display:block;border-radius:2px;flex:none}.legend-start{background:var(--start);border-radius:50%!important}.legend-goal{background:var(--goal);border-radius:50%!important}.legend-wall{background:var(--wall)}.legend-weight{background:var(--weight)}.legend-explored{background:var(--explored);border:1px solid color-mix(in srgb,var(--accent) 25%,var(--line))}.legend-path{background:var(--route);height:4px!important;width:15px!important}
.playback{border-bottom:1px solid var(--line);padding:0 0 10px;margin-bottom:10px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}.playback-controls{display:flex;align-items:center;gap:6px;flex-wrap:wrap}.play-toggle{min-width:90px}.timeline{flex:1;min-width:120px}.timeline>div:first-child{display:flex;justify-content:space-between;font-size:10px;color:var(--muted);gap:6px}.progress-track{height:5px;border-radius:5px;background:var(--surface3);overflow:hidden;margin-top:7px}.progress-track>div{height:100%;width:0%;background:var(--accent);border-radius:5px;transition:width .08s linear}
.analytics,.guide{margin-top:18px;padding:20px}.section-header{margin-bottom:18px}.empty{border:1px dashed var(--line);border-radius:11px;text-align:center;color:var(--muted);padding:30px 14px}.empty>span svg{width:28px;height:28px;color:var(--accent);margin-bottom:8px}.empty strong{display:block;color:var(--fg);font-size:14px}.empty p{font-size:12px;max-width:450px;margin:5px auto 0}.comparison-grid,.guide-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.comparison-card,.guide-grid article{border:1px solid var(--line);border-radius:10px;background:var(--surface2);padding:13px}.comparison-card{min-width:0}.comparison-card h3{display:flex;align-items:center;gap:6px;justify-content:space-between}.comparison-card small{color:var(--muted);font-size:10px;display:block;margin-top:8px}.mini-board{display:block;width:100%;height:auto;border-radius:5px;margin:10px 0 6px;background:var(--cell)}.comparison-card button{width:100%;margin-top:7px;min-height:30px;padding:6px}.chart-area{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:19px 0}.chart-area>div{border:1px solid var(--line);border-radius:10px;padding:15px}.chart-area p{color:var(--muted);font-size:11px;margin:3px 0 14px}.bars{display:grid;gap:10px}.bar-row{display:grid;grid-template-columns:72px minmax(0,1fr) 40px;align-items:center;gap:9px;font-size:11px}.bar-row>span:last-child{text-align:right;font-variant-numeric:tabular-nums}.bar-track{height:9px;border-radius:6px;background:var(--surface3);overflow:hidden}.bar-fill{height:100%;background:var(--accent);border-radius:6px;transition:width .65s ease}.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:10px}.studio table{border-collapse:collapse;width:100%;text-align:left;white-space:nowrap;font-size:12px}.studio th,.studio td{padding:11px 13px;border-bottom:1px solid var(--line)}.studio th{background:var(--surface2);font-size:10px;color:var(--muted);font-weight:700;text-transform:uppercase;letter-spacing:.4px}.studio tr:last-child td{border:0}.studio td:first-child{font-weight:650}.studio td button{min-height:28px;padding:6px 9px}.footnote{font-size:11px;color:var(--muted);margin-top:10px!important}.guide-grid article p{font-size:12px;color:var(--muted);line-height:1.6;margin:6px 0 12px}.guide-icon{display:inline-grid;place-items:center;color:var(--accent);background:var(--accent-soft);width:32px;height:32px;border-radius:8px;margin-bottom:9px}.guide code{font-size:10px;color:var(--accent);overflow-wrap:anywhere}.studio footer{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;color:var(--muted);padding:20px 3px;font-size:11px}.studio footer a:hover{color:var(--accent)}.studio [hidden]{display:none!important}
.canvas-panel:fullscreen{border:none;border-radius:0;overflow:auto;background:var(--surface);padding:24px;display:flex;flex-direction:column;align-items:stretch}.canvas-panel:fullscreen .canvas-shell{max-width:min(100%, calc((100vh - 260px) * 1.65));align-self:center}.canvas-panel:fullscreen .legend,.canvas-panel:fullscreen .playback{width:100%}
.canvas-panel:fullscreen {
    display: flex;
    flex-direction: column;
    padding: 20px 28px;
    overflow-y: auto;
}

.canvas-panel:fullscreen .canvas-shell {
    flex: 0 0 auto;
    width: min(
        100%,
        calc(
            var(--board-ratio, 1.667) *
            max(160px, calc(100dvh - 310px))
        )
    );
    max-width: 100%;
    margin-inline: auto;
}

.canvas-panel:fullscreen canvas {
    display: block;
    width: 100%;
    height: auto;
}

.canvas-panel:fullscreen .legend {
    justify-content: center;
    font-size: 13px;
    gap: 20px;
    flex-shrink: 0;
}


/* Keep simulation tools and playback within reach on typical laptop screens. */
@media(min-width:851px){
 .topbar{min-height:64px}
 .studio main{padding-top:22px}
 .intro{margin-bottom:18px}
 .controls{padding:15px;gap:6px}
 .panel-title{margin-bottom:3px}
 .controls select{min-height:36px;padding:8px 10px}
 .controls .field-label{margin-top:3px}
 .controls .algorithm-info{padding:9px}
 .controls .separator{margin:3px 0}
 .metric{padding:12px 14px}
 .canvas-panel .canvas-shell{width:min(100%,calc(var(--board-ratio,1.667) * clamp(280px,44vh,510px)));margin-inline:auto}
}
.studio input:disabled{opacity:.45;cursor:not-allowed}
.canvas-panel:fullscreen .canvas-shell{width:min(100%,calc(var(--board-ratio,1.667) * (100vh - 240px)));max-width:100%}
@media(max-width:1100px){.studio main{padding:24px 20px}.topbar{padding:0 20px}.layout{grid-template-columns:225px minmax(0,1fr);gap:12px}.controls{padding:14px}.metric{padding:11px}.metrics{gap:7px}.metric small{font-size:9px}}
@media(max-width:850px){.layout{grid-template-columns:minmax(0,1fr)}.controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px 13px;align-items:center}.panel-title,.separator,.algorithm-info{grid-column:1/-1}.controls .field-label{margin:0}.controls .check-label{padding:0}.controls .button.full{grid-column:span 1}.intro{align-items:flex-start;flex-direction:column}.intro-meta{justify-content:start}.topbar nav{display:none}.comparison-grid,.guide-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.canvas-panel{padding:12px}}
@media(max-width:520px){.studio main{padding:18px 12px}.topbar{padding:10px 12px;min-height:64px;gap:10px}.brand{gap:8px}.brand strong{font-size:16px}.brand small{font-size:9px}.brand-icon{width:32px;height:32px}.brand-icon svg{width:20px;height:20px}.top-actions{gap:5px}.theme-label{display:none}.top-actions select{min-width:82px;padding:7px}.top-actions .github{display:none}.metrics{grid-template-columns:repeat(2,minmax(0,1fr))}.metric strong{font-size:23px}.canvas-header h2{font-size:16px}.canvas-header p{font-size:11px}.tools{gap:3px}.tool{font-size:11px!important;padding:7px 6px}.tool svg{width:14px;height:14px}.quiet{font-size:11px!important}.legend{gap:8px}.playback{gap:10px}.playback-controls{width:100%}.timeline{width:100%}.analytics,.guide{padding:13px}.chart-area{grid-template-columns:1fr}.comparison-grid,.guide-grid{gap:8px}.comparison-card,.guide-grid article{padding:10px}.section-header{flex-wrap:wrap}.intro-meta .chip{font-size:10px}}
@media(prefers-reduced-motion:reduce){.studio *{animation-duration:.01ms!important;transition-duration:.01ms!important;scroll-behavior:auto!important}}
.studio.reduce *{animation-duration:.01ms!important;transition-duration:.01ms!important;scroll-behavior:auto!important}
"""

# The JavaScript renderer edits the board locally, calls Python once per search,
# and animates the exact ordered visited-node and route lists from that search.
JS = r"""
const ICONS = {
 route:'<circle cx="5" cy="6" r="2.5"/><circle cx="19" cy="18" r="2.5"/><path d="M7.5 6h9a4 4 0 0 1 0 8h-9a2 2 0 0 0 0 4h9"/>',
 cpu:'<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6" rx="1"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>',
 sliders:'<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2" fill="currentColor"/><circle cx="15" cy="12" r="2" fill="currentColor"/><circle cx="8" cy="18" r="2" fill="currentColor"/>',
 sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19m0-14-1.5 1.5m-11 11L5 19"/>',
 moon:'<path d="M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z"/>',
 github:'<path d="M9 19c-4 1.5-4-2-6-2.5m12 5v-3.9a3.4 3.4 0 0 0-.9-2.5c3-.3 6.2-1.5 6.2-7A5.5 5.5 0 0 0 19 4.3 5 5 0 0 0 19 1s-1.2-.4-4 1.5a13 13 0 0 0-6 0C6.2.6 5 1 5 1a5 5 0 0 0 0 3.3 5.5 5.5 0 0 0-1.5 3.8c0 5.5 3.2 6.7 6.2 7a3.4 3.4 0 0 0-.9 2.5v3.9"/>',
 shuffle:'<path d="m18 3 4 4-4 4M2 7h4c6 0 6 10 12 10h4m-4-4 4 4-4 4M2 17h4c2 0 3-1 4-3m4-4c1-2 2-3 4-3h4"/>',
 play:'<path d="m8 5 12 7-12 7Z" fill="currentColor" stroke="none"/>',
 pause:'<path d="M9 5v14m6-14v14" stroke-width="3"/>',
 chart:'<path d="M4 3v17h17M8 16v-5m5 5V6m5 10V9" stroke-width="2"/>',
 layers:'<path d="m12 3 9 5-9 5-9-5Zm-9 9 9 5 9-5m-18 5 9 5 9-5"/>',
 weight:'<path d="M9 7a3 3 0 1 1 6 0M6 8h12l3 12H3Z"/>',
 clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
 expand:'<path d="M9 4H4v5m11-5h5v5m0 6v5h-5M4 15v5h5"/>',
 wall:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 12h18M9 4v8m6 0v8"/>',
 erase:'<path d="m8 20-5-5a2 2 0 0 1 0-3L12 3a2 2 0 0 1 3 0l6 6a2 2 0 0 1 0 3l-8 8ZM7 8l9 9m-3 3h9"/>',
 start:'<circle cx="12" cy="12" r="9"/><path d="m10 8 6 4-6 4Z" fill="currentColor" stroke="none"/>',
 goal:'<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/>',
 trash:'<path d="M4 7h16M9 7V4h6v3m-9 0 1 13h10l1-13M10 11v5m4-5v5"/>',
 replay:'<path d="M3 12a9 9 0 1 1 3 7M3 12V5m0 7h7"/>',
 reset:'<path d="M20 11a8 8 0 1 0-2.5 6M20 11V5m0 6h-6"/>',
 step:'<path d="m5 5 10 7-10 7Z" fill="currentColor" stroke="none"/><path d="M18 5v14"/>',
 download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
 spark:'<path d="m12 2 2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5Z"/>',
 branch:'<circle cx="7" cy="5" r="2"/><circle cx="7" cy="19" r="2"/><circle cx="18" cy="5" r="2"/><path d="M7 7v10m11-10c0 6-11 2-11 10"/>',
 external:'<path d="M13 5h6v6m0-6-9 9m8 0v5H5V6h5"/>'
};
const icon = k => '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">'+(ICONS[k]||"")+'</svg>';
const NAMES = {astar:"A* Search", dijkstra:"Dijkstra", bfs:"BFS", dfs:"DFS"};
const INFO = {
 astar:["Heuristic search","Prioritizes cost + Manhattan distance. Optimal on this terrain."],
 dijkstra:["Cost-based search","Explores the lowest accumulated terrain cost. Optimal for positive weights."],
 bfs:["Uninformed search","Explores layer by layer. Finds the shortest route in steps, ignoring terrain weights."],
 dfs:["Uninformed search","Explores branches deeply. May find a route, but not necessarily the shortest."]
};
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const storageKey="pathfinder-studio-v2:"+location.pathname;
function readSaved(){try{return JSON.parse(sessionStorage.getItem(storageKey)||"null")}catch(_){return null}}
function saveValue(key,value){try{localStorage.setItem(key,value)}catch(_){}}
function getValue(key){try{return localStorage.getItem(key)}catch(_){return null}}
function roundedRect(ctx,x,y,w,h,r){ctx.beginPath();ctx.roundRect(x,y,w,h,Math.max(0,Math.min(r,w/2,h/2)));ctx.fill()}
function makeBoard(rows,cols,preset,density){
 const n=rows*cols, terrain=Array(n).fill(1);
 let start=Math.floor(rows*.32)*cols+Math.max(1,Math.floor(cols*.13));
 let goal=Math.floor(rows*.72)*cols+Math.min(cols-2,Math.floor(cols*.87));
 const index=(r,c)=>r*cols+c;
 if(preset==="demo"||preset==="weighted"){
   // Designed barriers with gaps and alternate corridors.
   const c1=Math.floor(cols*.30),c2=Math.floor(cols*.58),c3=Math.floor(cols*.79);
   for(let r=1;r<rows-2;r++){if(r!==Math.floor(rows*.27)&&r!==Math.floor(rows*.28))terrain[index(r,c1)]=0}
   for(let r=3;r<rows-1;r++){if(r!==Math.floor(rows*.62)&&r!==Math.floor(rows*.63))terrain[index(r,c2)]=0}
   for(let c=c1+3;c<c2-1;c++)terrain[index(Math.floor(rows*.47),c)]=0;
   for(let r=0;r<Math.floor(rows*.50);r++)terrain[index(r,c3)]=0;
   if(preset==="weighted"){
     for(let r=Math.floor(rows*.22);r<Math.floor(rows*.76);r++)for(let c=c1+1;c<c2;c++)if(terrain[index(r,c)]===1)terrain[index(r,c)]=5;
   }
 }else if(preset==="random"){
   for(let i=0;i<n;i++)if(Math.random()<density/100)terrain[i]=0;
 }else if(preset==="maze"){
   terrain.fill(0);
   const stack=[index(1,1)];terrain[stack[0]]=1;
   while(stack.length){
     const v=stack.at(-1),r=Math.floor(v/cols),c=v%cols;
     const choices=[[r+2,c],[r-2,c],[r,c+2],[r,c-2]].filter(([nr,nc])=>nr>0&&nr<rows-1&&nc>0&&nc<cols-1&&terrain[index(nr,nc)]===0);
     if(!choices.length){stack.pop();continue}
     const [nr,nc]=choices[Math.floor(Math.random()*choices.length)];
     terrain[index((r+nr)/2,(c+nc)/2)]=1;terrain[index(nr,nc)]=1;stack.push(index(nr,nc));
   }
   start=index(1,1);const lastR=(rows-2)%2?rows-2:rows-3,lastC=(cols-2)%2?cols-2:cols-3;
   goal=index(lastR,lastC);
 }
 terrain[start]=terrain[goal]=1;
 return {rows,cols,terrain,start,goal};
}

export default function(component){
 const {parentElement,data,setTriggerValue}=component;
 const root=parentElement.querySelector("#studio");
 if(!root)return;
 if(root.__controller){root.__controller.send=setTriggerValue;root.__controller.receive(data);return}
 const $=id=>root.querySelector("#"+id);
 root.querySelectorAll("[data-icon]").forEach(el=>el.insertAdjacentHTML("afterbegin",icon(el.dataset.icon)));
 const saved=readSaved();
 let board=(saved&&saved.board&&saved.board.terrain?.length===saved.board.rows*saved.board.cols)?saved.board:makeBoard(18,30,"demo",24);
 let algorithm=saved?.algorithm&&NAMES[saved.algorithm]?saved.algorithm:"astar", preset=saved?.preset||"demo", density=Number(saved?.density??24);
 let theme=getValue("pathfinder-theme")||"system";
 let reduced=getValue("pathfinder-reduced")==="true"||matchMedia("(prefers-reduced-motion: reduce)").matches;
 let speed=saved?.speed||"1", tool="wall", pending=saved?.pending||null;
 let result=null, comparisons=[], frame=0, playing=false, mode="idle", raf=0, last=0, generation=null, hover=-1, keyboard=-1, drag=null, miniCanvases=[];
 let cw=0,ch=0,palette={},timer=0;
 const canvas=$("board"), ctx=canvas.getContext("2d");
 const controller={send:setTriggerValue,receive};root.__controller=controller;
 const darkMedia=matchMedia("(prefers-color-scheme: dark)");
 function save(){
   try{sessionStorage.setItem(storageKey,JSON.stringify({board:generation?{...board,terrain:generation.target}:board,algorithm,preset,density,speed,pending}))}catch(_){}
 }
 function setTheme(){
   root.dataset.theme=theme==="system"?(darkMedia.matches?"dark":"light"):theme;
   $("theme").value=theme;
   $("theme").setAttribute("aria-label","Color theme: "+theme);
   root.querySelector(".theme-label").innerHTML=icon(root.dataset.theme==="dark"?"moon":"sun");
   // Match the surrounding Streamlit page as well.
   document.documentElement.style.setProperty("--pf-page-bg",root.dataset.theme==="dark"?"#0b101b":"#f4f6fb");
   palette={};
   const css=getComputedStyle(root);
   for(const k of ["cell","gridline","wall","weight","weight-bg","explored","route","start","goal","accent","surface","fg","muted"])palette[k]=css.getPropertyValue("--"+k).trim();
   render();
 }
 function setTool(t){
   tool=t;root.querySelectorAll("[data-tool]").forEach(b=>{const on=b.dataset.tool===t;b.classList.toggle("active",on);b.setAttribute("aria-pressed",String(on))});
   $("canvasHint").textContent=({wall:"Click or drag to draw walls. Drag either endpoint to move it.",erase:"Click or drag to clear walls and weighted cells.",weight:"Paint terrain with a movement cost of five.",start:"Click a cell to relocate the start marker.",goal:"Click a cell to relocate the goal marker."})[t];
 }
 function setStatus(label,type=""){
   const el=$("statusBadge");el.className="status-pill "+type;el.querySelector("span").textContent=label;
 }
 function setPhase(text,percent){
   if($("phase").textContent!==text)$("phase").textContent=text;$("percent").textContent=percent+"%";$("progress").style.width=percent+"%";
 }
 function controls(){
   $("run").disabled=!!pending;$("compare").disabled=!!pending;
   $("run").innerHTML=icon("play")+(pending?" Computing…":" Visualize search");
   $("playPause").disabled=!!pending;
   $("playPause").innerHTML=icon(playing?"pause":"play")+(playing?" Pause":(mode==="done"?" Replay":" Play"));
   $("step").disabled=!result||!!pending||mode==="done";
   $("replay").disabled=!result||!!pending;
 }
 function resetMetrics(){
   $("metricSteps").textContent="—";$("metricNodes").textContent="0";$("metricCost").textContent="—";$("metricTime").textContent="—";$("nodesSub").textContent="Waiting for search";
 }
 function clearComparison(){
   comparisons=[];miniCanvases=[];$("comparisonCards").replaceChildren();$("compareEmpty").hidden=false;$("compareResults").hidden=true;$("export").disabled=true;
 }
 function stopAnimation(){playing=false;if(raf)cancelAnimationFrame(raf);raf=0;last=0;}
 function clearSearch(invalidateComparison=true){
   stopAnimation();generation=null;result=null;frame=0;mode="idle";pending=null;clearTimeout(timer);
   if(invalidateComparison)clearComparison();
   resetMetrics();setStatus("Ready");setPhase("Ready to search",0);controls();save();render();
 }
 function refreshSettings(){
   $("algorithm").value=algorithm;$("algoTag").textContent=INFO[algorithm][0];$("algoDesc").textContent=INFO[algorithm][1];
   $("preset").value=preset;$("density").value=density;$("density").disabled=preset!=="random";$("densityValue").textContent=density+"%";$("size").value=board.rows+","+board.cols;
   $("speed").value=speed;$("speedValue").textContent=speed==="instant"?"Instant":speed+"×";
   $("reduced").checked=reduced;root.classList.toggle("reduce",reduced);
   $("boardSize").textContent=board.rows+" × "+board.cols+" grid";
   canvas.style.aspectRatio=board.cols+"/"+board.rows; $("canvasShell").style.setProperty("--board-ratio",board.cols/board.rows);
 }
 function resize(){
   const box=canvas.getBoundingClientRect();
   if(box.width<1)return;
   cw=box.width;ch=box.height;
   const dpr=Math.min(2,window.devicePixelRatio||1);
   const w=Math.round(cw*dpr),h=Math.round(ch*dpr);
   if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
   ctx.setTransform(dpr,0,0,dpr,0,0);render();
 }
 function traceLength(r){return r.visited.length+r.path.length+Math.max(0,r.path.length-1)}
 function drawBoard(context,w,h,b,r,phaseFrame,options={}){
   if(!w||!h||!palette.cell)return;
   const cellW=w/b.cols,cellH=h/b.rows,unit=Math.min(cellW,cellH),gap=Math.max(.6,unit*.055);
   context.clearRect(0,0,w,h);context.fillStyle=palette.cell;context.fillRect(0,0,w,h);
   const nodeCount=r?Math.min(r.visited.length,Math.floor(phaseFrame)):0;
   const explored=new Set(r?r.visited.slice(0,nodeCount):[]);
   const pathProgress=r?clamp(phaseFrame-r.visited.length,0,r.path.length):0;
   const xy=i=>[(i%b.cols+.5)*cellW,(Math.floor(i/b.cols)+.5)*cellH];
   for(let i=0;i<b.terrain.length;i++){
     const x=i%b.cols*cellW,y=Math.floor(i/b.cols)*cellH,v=b.terrain[i];
     if(v===0||v===5||explored.has(i)){
       context.fillStyle=v===0?palette.wall:v===5?palette["weight-bg"]:palette.explored;
       roundedRect(context,x+gap,y+gap,cellW-gap*2,cellH-gap*2,unit*.12);
       if(v===5&&unit>12){context.fillStyle=palette.weight;context.font="600 "+Math.max(8,unit*.42)+"px system-ui";context.textAlign="center";context.textBaseline="middle";context.fillText("5",x+cellW/2,y+cellH/2)}
       if(v===5&&explored.has(i)){context.fillStyle=palette.accent;context.globalAlpha=.16;context.fillRect(x+gap,y+gap,cellW-gap*2,cellH-gap*2);context.globalAlpha=1}
     }
   }
   context.strokeStyle=palette.gridline;context.lineWidth=.7;context.beginPath();
   for(let c=1;c<b.cols;c++){context.moveTo(c*cellW,0);context.lineTo(c*cellW,h)}
   for(let rr=1;rr<b.rows;rr++){context.moveTo(0,rr*cellH);context.lineTo(w,rr*cellH)}
   context.stroke();
   if(r&&pathProgress>0&&r.path.length){
     const count=Math.min(r.path.length,Math.max(1,Math.floor(pathProgress)));
     const [x,y]=xy(r.path[0]);context.beginPath();context.moveTo(x,y);
     for(let i=1;i<count;i++)context.lineTo(...xy(r.path[i]));
     if(count<r.path.length&&pathProgress%1>0){const [ax,ay]=xy(r.path[count-1]),[bx,by]=xy(r.path[count]);context.lineTo(ax+(bx-ax)*(pathProgress%1),ay+(by-ay)*(pathProgress%1))}
     context.lineCap="round";context.lineJoin="round";context.strokeStyle=palette.route;context.lineWidth=Math.max(2.5,unit*.22);context.stroke();
   }
   function marker(i,isStart){
     const [x,y]=xy(i),rad=unit*.35;
     context.fillStyle=isStart?palette.start:palette.goal;
     context.beginPath();context.arc(x,y,rad,0,Math.PI*2);context.fill();
     context.strokeStyle="#fff";context.fillStyle="#fff";context.lineWidth=Math.max(1,unit*.065);
     if(isStart){context.beginPath();context.moveTo(x-rad*.25,y-rad*.53);context.lineTo(x+rad*.54,y);context.lineTo(x-rad*.25,y+rad*.53);context.closePath();context.fill()}
     else{context.beginPath();context.arc(x,y,rad*.58,0,Math.PI*2);context.stroke();context.beginPath();context.arc(x,y,Math.max(1,rad*.18),0,Math.PI*2);context.fill()}
   }
   marker(b.start,true);marker(b.goal,false);
   // The agent travels along the connected route after reconstruction.
   if(r&&r.path.length>1&&phaseFrame>=r.visited.length+r.path.length){
     const agent=clamp(phaseFrame-r.visited.length-r.path.length,0,r.path.length-1);
     const a=Math.floor(agent),f=agent-a,[x1,y1]=xy(r.path[a]),[x2,y2]=xy(r.path[Math.min(a+1,r.path.length-1)]);
     if(agent<r.path.length-1){const x=x1+(x2-x1)*f,y=y1+(y2-y1)*f;context.fillStyle="#fff";context.beginPath();context.arc(x,y,Math.max(2,unit*.20),0,Math.PI*2);context.fill();context.strokeStyle=palette.route;context.lineWidth=2;context.stroke()}
   }
   if(options.hover>=0&&options.hover<b.terrain.length){const i=options.hover;context.strokeStyle=palette.accent;context.lineWidth=1.7;context.strokeRect(i%b.cols*cellW+2,Math.floor(i/b.cols)*cellH+2,Math.max(1,cellW-4),Math.max(1,cellH-4))}
 }
 function render(){
   drawBoard(ctx,cw,ch,board,result,frame,{hover:hover>=0?hover:keyboard});
   const progress=result?(traceLength(result)?clamp(frame/traceLength(result),0,1):1):1;
   for(const mini of miniCanvases){
     const w=mini.canvas.width,h=mini.canvas.height;
     drawBoard(mini.canvas.getContext("2d"),w,h,board,mini.result,progress*traceLength(mini.result),{hover:-1});
   }
 }
 function updateFrame(){
   if(!result)return;
   const v=result.visited.length,p=result.path.length,total=traceLength(result);
   const count=Math.min(v,Math.floor(frame));
   $("metricNodes").textContent=count;$("nodesSub").textContent=v?"of "+v+" expanded nodes":"No expanded nodes";
   $("metricTime").textContent=result.ms.toFixed(3);
   if(frame>=v){$("metricSteps").textContent=result.steps??"—";$("metricCost").textContent=result.cost??"—"}
   else{$("metricSteps").textContent="—";$("metricCost").textContent="—"}
   const percent=total?Math.min(100,Math.floor(frame/total*100)):100;
   if(frame>=total){
     frame=total;playing=false;mode="done";
     setStatus(p?"Path found":"No route",p?"success":"failure");setPhase(p?"Destination reached":"No path exists",100);
   }else{
     mode="trace";setStatus(playing?"Running":"Paused","running");
     setPhase(frame<v?"Exploring search space":frame<v+p?"Reconstructing route":"Agent following route",percent);
   }
   controls();render();
 }
 function loop(t){
   raf=0;if(!root.isConnected)return;
   if(generation){
     const delta=last?Math.min(70,t-last):16;last=t;
     generation.pos+=delta*.8;
     const count=Math.min(generation.order.length,Math.floor(generation.pos));
     while(generation.applied<count){const i=generation.order[generation.applied++];board.terrain[i]=generation.target[i]}
     setPhase("Building environment",generation.order.length?Math.round(count/generation.order.length*100):100);render();
     if(count>=generation.order.length){generation=null;last=0;setStatus("Ready");setPhase("Ready to search",0);save();return}
     raf=requestAnimationFrame(loop);return;
   }
   if(!playing||!result)return;
   const delta=last?Math.min(80,t-last):16;last=t;
   frame=Math.min(traceLength(result),frame+delta*.052*Number(speed==="instant"?10:speed));
   updateFrame();if(playing)raf=requestAnimationFrame(loop);
 }
 function startPlayback(){
   if(!result)return;
   if(mode==="done")frame=0;
   if(reduced||speed==="instant"){frame=traceLength(result);playing=false;updateFrame();return}
   playing=true;last=0;updateFrame();if(playing&&!raf)raf=requestAnimationFrame(loop);
 }
 function loadResult(r,autoplay=true){
   stopAnimation();result=r;frame=0;mode="trace";resetMetrics();
   if(autoplay)startPlayback();else updateFrame();
 }
 function finishGeneration(){
   if(generation){board.terrain=generation.target.slice();generation=null;stopAnimation();setStatus("Ready");setPhase("Ready to search",0);save();render()}
 }
 function generate(useAnimation=true){
   clearSearch();const [rows,cols]=$("size").value.split(",").map(Number);
   const next=makeBoard(rows,cols,preset,density);board=next;hover=keyboard=-1;refreshSettings();
   const order=next.terrain.map((v,i)=>v!==1?i:-1).filter(i=>i>=0);
   if(useAnimation&&!reduced&&speed!=="instant"&&order.length){
     generation={target:next.terrain.slice(),order,applied:0,pos:0};board.terrain=Array(rows*cols).fill(1);
     setStatus("Generating","running");setPhase("Building environment",0);last=0;raf=requestAnimationFrame(loop);
   }
   resize();save();
 }
 function request(modeName){
   if(pending)return;
   finishGeneration();clearSearch(modeName==="compare");const id=crypto.randomUUID?.()||Date.now()+"-"+Math.random();
   pending=id;save();setStatus("Computing","running");setPhase("Python is computing the search trace…",0);controls();
   timer=setTimeout(()=>{if(pending===id){pending=null;save();setStatus("Timed out","failure");setPhase("No response from Python. Try again.",0);controls()}},18000);
   controller.send("request",{id,mode:modeName,algorithm,rows:board.rows,cols:board.cols,terrain:board.terrain.slice(),start:board.start,goal:board.goal});
 }
 function receive(reply){
   if(!reply||!pending||reply.id!==pending)return;
   pending=null;clearTimeout(timer);save();controls();
   if(reply.error){setStatus("Error","failure");setPhase(reply.error,0);return}
   if(!reply.results?.length)return;
   if(reply.mode==="compare"){comparisons=reply.results;buildComparison()}
   const selected=reply.results.find(r=>r.algorithm===algorithm)||reply.results[0];
   loadResult(selected,true);
 }
 function buildComparison(){
   $("compareEmpty").hidden=true;$("compareResults").hidden=false;$("export").disabled=false;
   $("comparisonCards").replaceChildren();$("comparisonRows").replaceChildren();miniCanvases=[];
   for(const r of comparisons){
     const card=document.createElement("article");card.className="comparison-card";
     card.innerHTML='<h3>'+NAMES[r.algorithm]+' <span class="pill">'+(r.path.length?"Found":"Blocked")+'</span></h3><canvas class="mini-board" aria-label="'+NAMES[r.algorithm]+' search preview"></canvas><small>'+r.visited.length+' nodes · '+(r.cost??"—")+' cost</small><button class="button secondary" type="button">'+icon("play")+' Replay</button>';
     const mini=card.querySelector("canvas");mini.width=320;mini.height=Math.round(320*board.rows/board.cols);miniCanvases.push({canvas:mini,result:r});
     card.querySelector("button").onclick=()=>chooseComparison(r);
     $("comparisonCards").append(card);
     const tr=document.createElement("tr");
     tr.innerHTML="<td>"+NAMES[r.algorithm]+"</td><td>"+(r.path.length?"Found":"No route")+"</td><td>"+(r.steps??"—")+"</td><td>"+(r.cost??"—")+"</td><td>"+r.visited.length+"</td><td>"+r.ms.toFixed(4)+"</td><td><button class='button secondary'>"+icon("play")+" Replay</button></td>";
     tr.querySelector("button").onclick=()=>chooseComparison(r);$("comparisonRows").append(tr);
   }
   bars("nodeBars",r=>r.visited.length);bars("costBars",r=>r.cost);
 }
 function bars(id,get){
   const box=$(id);box.replaceChildren();const max=Math.max(1,...comparisons.map(r=>get(r)||0));
   for(const r of comparisons){
     const v=get(r),row=document.createElement("div");row.className="bar-row";
     row.innerHTML='<span>'+NAMES[r.algorithm]+'</span><div class="bar-track"><div class="bar-fill" style="width:0%"></div></div><span>'+(v??"—")+'</span>';
     box.append(row);const bar=row.querySelector(".bar-fill");
     requestAnimationFrame(()=>{bar.style.width=(v==null?0:v/max*100)+"%"});
   }
 }
 function chooseComparison(r){
   algorithm=r.algorithm;refreshSettings();save();loadResult(r,true);$("canvasPanel").scrollIntoView({behavior:reduced?"instant":"smooth",block:"center"});
 }
 function cellFromEvent(e){
   const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
   if(x<0||y<0||x>=r.width||y>=r.height)return -1;
   return Math.floor(y/r.height*board.rows)*board.cols+Math.floor(x/r.width*board.cols);
 }
 function paint(i,kind){
   if(i<0)return;
   if(kind==="start"||kind==="goal"){
     const other=kind==="start"?"goal":"start";if(i===board[other])return;
     board[kind]=i;board.terrain[i]=1;
   }else if(i!==board.start&&i!==board.goal){
     board.terrain[i]=kind==="wall"?0:kind==="weight"?5:1;
   }
 }
 function paintLine(from,to,kind){
   if(from<0||kind==="start"||kind==="goal"){paint(to,kind);return}
   let x0=from%board.cols,y0=Math.floor(from/board.cols),x1=to%board.cols,y1=Math.floor(to/board.cols);
   let dx=Math.abs(x1-x0),sx=x0<x1?1:-1,dy=-Math.abs(y1-y0),sy=y0<y1?1:-1,err=dx+dy;
   while(true){paint(y0*board.cols+x0,kind);if(x0===x1&&y0===y1)break;const e2=2*err;if(e2>=dy){err+=dy;x0+=sx}if(e2<=dx){err+=dx;y0+=sy}}
 }
 canvas.addEventListener("pointerdown",e=>{
   if(e.button!==0||pending)return;const i=cellFromEvent(e);if(i<0)return;e.preventDefault();finishGeneration();clearSearch();canvas.focus({preventScroll:true});canvas.setPointerCapture(e.pointerId);
   drag={kind:i===board.start?"start":i===board.goal?"goal":tool,last:i};paint(i,drag.kind);hover=i;render();
 });
 canvas.addEventListener("pointermove",e=>{
   const i=cellFromEvent(e);hover=i;$("coord").textContent=i<0?"ROW — · COL —":"ROW "+(Math.floor(i/board.cols)+1)+" · COL "+(i%board.cols+1);
   if(drag&&i>=0&&drag.last!==i){paintLine(drag.last,i,drag.kind);drag.last=i}
   render();
 });
 const endDrag=()=>{if(drag){drag=null;save();render()}};
 canvas.addEventListener("pointerup",endDrag);canvas.addEventListener("pointercancel",endDrag);canvas.addEventListener("lostpointercapture",endDrag);canvas.addEventListener("pointerleave",()=>{hover=-1;$("coord").textContent="ROW — · COL —";render()});
 canvas.addEventListener("keydown",e=>{
   if(pending)return;
   if(keyboard<0)keyboard=board.start;
   let r=Math.floor(keyboard/board.cols),c=keyboard%board.cols;
   if(e.key==="ArrowUp")r--;else if(e.key==="ArrowDown")r++;else if(e.key==="ArrowLeft")c--;else if(e.key==="ArrowRight")c++;else if(e.key===" "||e.key==="Enter"){e.preventDefault();finishGeneration();clearSearch();paint(keyboard,tool);save();render();return}else return;
   e.preventDefault();keyboard=clamp(r,0,board.rows-1)*board.cols+clamp(c,0,board.cols-1);hover=-1;$("coord").textContent="ROW "+(Math.floor(keyboard/board.cols)+1)+" · COL "+(keyboard%board.cols+1);render();
 });
 canvas.addEventListener("blur",()=>{keyboard=-1;render()});
 root.querySelectorAll("[data-tool]").forEach(b=>b.onclick=()=>setTool(b.dataset.tool));
 $("run").onclick=()=>request("run");$("compare").onclick=()=>request("compare");
 $("playPause").onclick = () => {if (!result) {request("run");return;}if (playing) {stopAnimation();updateFrame();} else {startPlayback();}};
 $("replay").onclick=()=>{stopAnimation();frame=0;mode="trace";startPlayback()};
 $("step").onclick=()=>{stopAnimation();if(result){frame=Math.min(frame+1,traceLength(result));updateFrame()}};
 $("resetSearch").onclick=()=>{finishGeneration();clearSearch(false)};
 $("clearBoard").onclick=()=>{finishGeneration();clearSearch();board.terrain.fill(1);preset="empty";refreshSettings();save();render()};
 $("generate").onclick=()=>generate();
 $("preset").onchange=e=>{preset=e.target.value;generate()};
 $("size").onchange=()=>generate();
 $("density").oninput=e=>{density=Number(e.target.value);$("densityValue").textContent=density+"%";save()};
 $("algorithm").onchange=e=>{algorithm=e.target.value;finishGeneration();clearSearch(false);refreshSettings();save()};
 $("speed").onchange=e=>{speed=e.target.value;refreshSettings();save();if(playing&&speed==="instant"){stopAnimation();frame=traceLength(result);updateFrame()}};
 $("reduced").onchange=e=>{reduced=e.target.checked;saveValue("pathfinder-reduced",String(reduced));refreshSettings();if(reduced){finishGeneration();if(playing&&result){stopAnimation();frame=traceLength(result);updateFrame()}}};
 $("theme").onchange=e=>{theme=e.target.value;saveValue("pathfinder-theme",theme);setTheme()};
 darkMedia.addEventListener("change",()=>{if(theme==="system"&&root.isConnected)setTheme()});
 $("fullscreen").onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $("canvasPanel").requestFullscreen()}catch(_){setPhase("Fullscreen is unavailable in this browser.",Number($("percent").textContent.replace("%",""))||0)}};
 root.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{root.querySelectorAll("nav button").forEach(n=>n.classList.toggle("nav-active",n===b));$(b.id==="analyticsNav"?"analytics":b.id==="guideNav"?"guide":"workspace").scrollIntoView({behavior:reduced?"instant":"smooth",block:"start"})});
 $("export").onclick=()=>{
   if(!comparisons.length)return;
   const csv=["Algorithm,Found,Steps,Cost,Nodes explored,Execution time (ms)",...comparisons.map(r=>[NAMES[r.algorithm],r.path.length?"Yes":"No",r.steps??"",r.cost??"",r.visited.length,r.ms].join(","))].join("\n");
   const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"})),a=document.createElement("a");a.href=url;a.download="pathfinder-comparison.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 };
 const observer=new ResizeObserver(()=>{if(root.isConnected)resize();else observer.disconnect()});observer.observe(canvas);
 refreshSettings();setTool(tool);setTheme();resize();controls();
 if(pending){setStatus("Computing","running");setPhase("Waiting for Python…",0);timer=setTimeout(()=>{if(pending){pending=null;save();setStatus("Ready");setPhase("Ready to retry",0);controls()}},18000)}
 receive(data);
}
"""


def main():
    import streamlit as st

    st.set_page_config(page_title="PathFinder AI | Search Studio", page_icon="🧭",
                       layout="wide", initial_sidebar_state="collapsed")
    # Remove Streamlit chrome and standard spacing; all app UI is custom.
    st.html("""
    <style>
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        background: var(--pf-page-bg, #0b101b) !important;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
    [data-testid="stSidebar"], [data-testid="stStatusWidget"], #MainMenu,
    footer {display:none!important;}
    [data-testid="stMainBlockContainer"], .block-container {
        max-width:none!important; padding:0!important; margin:0!important;
    }
    [data-testid="stVerticalBlock"] {gap:0!important;}
    [data-testid="stElementContainer"]:has(> [data-testid="stHtml"]) {
        height:0!important; min-height:0!important; overflow:hidden!important;
    }
    </style>
    """)
    studio = st.components.v2.component("pathfinder_ai_studio", html=HTML, css=CSS, js=JS)
    result = studio(
        data=st.session_state.get("pathfinder_reply"),
        key="pathfinder_studio",
        on_request_change=lambda: None,
    )
    req = result.request
    if isinstance(req, dict) and req.get("id") and req.get("id") != st.session_state.get("pathfinder_last_request"):
        st.session_state["pathfinder_last_request"] = req.get("id")
        try:
            st.session_state["pathfinder_reply"] = process_request(req)
        except (TypeError, ValueError, KeyError) as exc:
            st.session_state["pathfinder_reply"] = {"id": req.get("id"), "error": str(exc)}
        st.rerun()


if __name__ == "__main__":
    main()

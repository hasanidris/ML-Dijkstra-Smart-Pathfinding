"""Supplemental verification of the unchanged academic source."""
import contextlib
import io
import math
from pathlib import Path
import random
import runpy

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "main.py"

def require(condition, message):
    if not condition:
        raise AssertionError(message)

def close(actual, expected):
    return math.isclose(float(actual), expected, rel_tol=1e-8, abs_tol=1e-8)

def brute_force_cost(graph, start, end):
    """Independent enumeration of simple paths in a tiny nonnegative graph."""
    def walk(node, visited):
        if node == end:
            return 0
        costs = [
            weight + walk(neighbor, visited | {neighbor})
            for neighbor, weight in graph.get(node, {}).items()
            if neighbor not in visited
        ]
        return min(costs, default=math.inf)
    return walk(start, {start})

def check_path(graph, start, end, search):
    cost, path = search(graph, start, end)
    expected = brute_force_cost(graph, start, end)
    require(cost == expected, f"Shortest path cost differs: {start} -> {end}")
    if math.isinf(expected):
        require(path == [], "Unreachable graph should return empty path")
    else:
        require(path[0] == start and path[-1] == end, "Invalid path endpoints")
        require(len(path) == len(set(path)), "Path should not revisit a vertex")
        require(sum(graph[a][b] for a, b in zip(path, path[1:])) == cost,
                "Reported route cost differs from edge weights")

def main():
    # Run the original script without altering its graph, dataset, or algorithm.
    with contextlib.redirect_stdout(io.StringIO()) as output:
        state = runpy.run_path(str(SOURCE), run_name="__main__")
    print(output.getvalue().strip())
    require(state["df"].shape == (15, 6), "Unexpected embedded data shape")
    require(state["df"]["Link_ID"].nunique() == 5, "Unexpected link count")
    require(state["X"].shape == (15, 2), "Unexpected feature shape")
    require(not state["df"].isna().any().any(), "Missing data")

    model = state["ml_model"]
    predictions = model.predict(state["X"])
    require(close(mean_squared_error(state["y"], predictions), 33.946487175839785),
            "Training MSE differs")
    require(close(mean_absolute_error(state["y"], predictions), 5.174858552540514),
            "Training MAE differs")
    require(close(r2_score(state["y"], predictions), 0.9396466361034503),
            "Training R-squared differs")
    require(state["static_path"] == ["Library", "Science Building", "Engineering Hall"]
            and state["static_cost"] == 20, "Static path differs")
    require(state["ai_path"] == ["Library", "Student Center", "Engineering Hall"],
            "Predicted-latency path differs")
    require(close(state["delay_short_path"], 55.64179891644204)
            and close(state["delay_alt_path"], 1.6646036971736926)
            and close(state["ai_cost"], 3.329207394347385), "Predicted delays differ")
    require(all(weight >= 0 for edges in state["dynamic_graph"].values()
                for weight in edges.values()), "Negative scenario edge")

    search = state["dijkstra"]
    # Independent tests on known edge cases, including zero-weight edges.
    check_path({"A": {"B": 2, "C": 10}, "B": {"C": 3}, "C": {}}, "A", "C", search)
    check_path({"A": {"B": 0}, "B": {"C": 0}, "C": {}}, "A", "C", search)
    check_path({"A": {}, "B": {}}, "A", "B", search)
    check_path({"A": {}}, "A", "A", search)

    # Small graphs allow exhaustive validation independently of Dijkstra.
    rng = random.Random(3316)
    vertices = list("ABCDE")
    queries = 0
    for _ in range(200):
        graph = {
            a: {b: rng.randint(0, 25) for b in vertices if a != b and rng.random() < 0.40}
            for a in vertices
        }
        for start in vertices:
            for end in vertices:
                check_path(graph, start, end, search)
                queries += 1
    print("PASS: 15 embedded records, 5 link IDs and 2 input features")
    print("PASS: regression training metrics and scenario delay predictions")
    print("PASS: both original routing paths and physical cost")
    print("PASS: all scenario edge weights are nonnegative")
    print("PASS: 4 explicit shortest-path edge cases")
    print(f"PASS: {queries} shortest-path queries on 200 random nonnegative directed graphs")
    print("All supplemental verification checks passed.")

if __name__ == "__main__":
    main()

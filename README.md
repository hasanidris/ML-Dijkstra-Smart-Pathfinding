# Smart Pathfinding in Computer Networks

**A machine learning approach to Dijkstra's algorithm**

An academic Computer Networks research project that combines multiple linear regression and a custom heap-based Dijkstra shortest-path algorithm. The application uses predicted link latency instead of fixed physical costs to choose a route through a small simulated campus network.

The original Python implementation is preserved. The project includes its original conceptual diagrams, actual reproduced routing results, model-fit metrics and a supplemental verification script.

## Demonstration

At 18:00, the example assumes high traffic (850 Mbps) on the route through Science Building and low traffic (150 Mbps) on the route through Student Center.

```mermaid
flowchart LR
    L["Library"] -->|"Static: 10 / Predicted: 55.64 ms"| S["Science Building"]
    S -->|"Static: 10 / Predicted: 55.64 ms"| E["Engineering Hall"]
    L -->|"Static: 25 / Predicted: 1.66 ms"| C["Student Center"]
    C -->|"Static: 25 / Predicted: 1.66 ms"| E
    linkStyle 0,1 stroke:#dc2626,stroke-width:2px
    linkStyle 2,3 stroke:#16a34a,stroke-width:3px
```

| Route | Static Cost | Predicted End-to-End Delay | Selected By |
| --- | ---: | ---: | --- |
| Library → Science Building → Engineering Hall | **20** | 111.28 ms | Static Dijkstra |
| Library → Student Center → Engineering Hall | 50 | **3.33 ms** | ML-weighted Dijkstra |

The two paths each have two links. The model predicts lower latency on the physically longer alternative, so Dijkstra selects the Student Center route when predicted delays are used as link weights.

Within this example, the alternative's predicted latency is approximately **97.01% lower** than that of the congested route. This is a comparison between two model-estimated delays in a simulation, not a measured real-network performance improvement. Static cost is dimensionless in the code and is not directly comparable with delay in milliseconds.

### Actual Console Execution

```text
[System] Loading historical network data...
[System] Training ML Regression Model...
[System] ML Model Trained Successfully.

[Alert] Heavy Traffic Detected at 18.0:00.
[Routing] Original Static Path: Library -> Science Building -> Engineering Hall (Physical Distance: 20)
[Routing] AI Optimized Path: Library -> Student Center -> Engineering Hall (Estimated Delay: 3.3ms)
[Success] Packets routed successfully via optimal path.
```

The original console's final success message describes simulated route selection; the script does not send real packets. See the [reproduced execution log](results/execution_log.txt) and [route comparison data](results/routing_comparison.csv).

## Project Objectives

- Model the relationship between traffic volume, time of day and link delays.
- Train a lightweight multiple linear regression model on an embedded sample dataset.
- Represent a directed network as an adjacency dictionary with weighted edges.
- Implement Dijkstra's algorithm from scratch using Python's `heapq` priority queue.
- Compare shortest-physical-cost routing with predicted-lowest-latency routing.
- Demonstrate the time and space tradeoffs of integrating ML inference into routing.

## Dataset and Regression Model

The original Python file embeds a compact CSV dataset, so no separate historical data file or external download is needed.

| Dataset characteristic | Value |
| --- | ---: |
| Historical sample records | 15 |
| Distinct link IDs represented | 5 |
| Input features used by the regression | 2 |
| Target variable | Recorded link delay (ms) |
| Routing graph in the example | 4 nodes, 4 directed edges |

The sample dataset contains link IDs, source and destination node names, time of day (hours), traffic volume (Mbps), and recorded-delay example values (ms). It is used as an illustrative training dataset, not evidence of live campus network measurements. The routing scenario uses four of the five links represented in the embedded data.

The regression fits the following model with scikit-learn's `LinearRegression`:

$$\widehat{d} = \beta_0 + \beta_1 t + \beta_2 v$$

where $t$ is time of day in hours, $v$ is traffic volume in Mbps and $\widehat{d}$ is predicted link latency in milliseconds.

The reference fit produced:

| Coefficient | Fitted Value |
| --- | ---: |
| Intercept | -6.608615 |
| Time of day | -0.182962 |
| Traffic volume | 0.077110 |

### Regression Fit Results

| Metric | Value |
| --- | ---: |
| Mean squared error | 33.9465 ms² |
| Root mean squared error | 5.8264 ms |
| Mean absolute error | 5.1749 ms |
| R² | 0.93965 |

These are **in-sample fit metrics on the same 15 records used for training**, not independent predictive validation. A real deployment would require more representative time-series data and a separate temporally appropriate evaluation set.

See [machine-readable regression fit results](results/regression_metrics.csv).

## Algorithm Workflow

1. Parse the embedded CSV using pandas.
2. Select time of day and traffic volume as features and delay as the regression target.
3. Fit scikit-learn's multiple linear regression model.
4. Build the static campus graph and find the least-cost path.
5. Predict the delay at the selected high- and low-traffic conditions.
6. Assign the predicted delays to the corresponding directed edges.
7. Run the same Dijkstra implementation on the updated graph.
8. Print both selected paths and their respective costs.

The source uses a custom Dijkstra implementation with heap queue, visited set and path tracking; it does not depend on NetworkX. Scikit-learn uses its linear least-squares solver for this model rather than a custom gradient descent loop.

### Mathematical Foundation

For a directed graph $G=(V,E)$, assign each edge its predicted delay:

$$w(u,v)=\widehat{d}(t,\text{traffic}_{u,v})$$

Dijkstra's algorithm finds the path with minimum total nonnegative edge cost. Its relaxation rule can be expressed as:

$$d(v)=\min\big(d(v),\ d(u)+w(u,v)\big)$$

In the supplied scenario, all predicted weights are positive. The algorithm requires nonnegative edge weights; unconstrained regression can predict negative delays for other inputs, which should be handled before pathfinding in a production version.

## Original Conceptual Illustrations

The following figures were prepared for the original research project. They illustrate the routing concept and regression intuition; their example topologies, point samples and labels are **not** the actual four-node program output or 15-record regression fit described above.

<details>
<summary>View the original conceptual diagrams</summary>

### Congested versus uncongested routing

![Conceptual comparison of two routes with example congestion costs](assets/conceptual_congestion_routing.png)

### Intuition behind regression

![Illustrative linear regression relationship between traffic volume and network delay](assets/conceptual_regression.png)

### Weighted directed graph

![Conceptual directed graph with example latency weights](assets/conceptual_weighted_graph.png)

</details>

## Complexity and RAD³

For a sparse graph, conventional heap-based Dijkstra has typical time complexity O((V + E) log V). The original lazy heap implementation may hold multiple entries for a vertex, so heap operations can be bounded by O(E log E) in general. Predicting a linear-model cost separately for each of E edges takes O(EF) arithmetic, where F is the number of input features. The example reuses two predictions across its four edges.

A conventional graph and priority queue use O(V + E) storage. The original implementation also stores entire path lists rather than reconstructing the route from predecessors, adding path-copying overhead (up to O(V²) total copied path elements in the worst case). The training dataset needs O(NF) feature storage, and the fitted coefficients need O(F) space.

The project follows a Rapid Application Design, Development and Deployment (RAD³) approach by using a lightweight model, a standard Python graph representation and embedded data. No external database, network controller or live routing infrastructure is required.

## Repository Structure

```text
ML-Dijkstra-Smart-Pathfinding/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── main.py
├── assets/
│   ├── conceptual_congestion_routing.png
│   ├── conceptual_regression.png
│   └── conceptual_weighted_graph.png
├── results/
│   ├── execution_log.txt
│   ├── routing_comparison.csv
│   └── regression_metrics.csv
└── scripts/
    └── verify_project.py
```

The original source is unchanged. The figures are kept as original conceptual illustrations; the CSV files and execution log contain independently reproduced numerical results. IDE cache files, the research report and the old desktop screenshot containing a local filesystem path are not included.

## Installation and Usage

### Requirements

- Python 3.12 (tested with Python 3.12.16).
- pandas and scikit-learn, along with their scientific computing dependencies.
- No additional dataset or external services.

From the repository root:

```bash
python -m venv .venv
```

Activate your virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the tested package versions and run the project:

```bash
python -m pip install -r requirements.txt
python src/main.py
```

Alternatively, open the source file in a configured Visual Studio Python project, VS Code or another Python development environment. Both routing paths and their respective costs are printed in the console.

## Verification

The supplemental verification script runs the original source, validates the embedded data, reproduces regression and routing results, and compares the custom Dijkstra function against independent exhaustive simple-path enumeration.

| Verification | Result |
| --- | --- |
| Embedded data shape | 15 × 6 |
| Input features and distinct link IDs | 2 features, 5 link IDs |
| Regression fit metrics | Reproduced |
| Original static route | Passed |
| Original ML-weighted route | Passed |
| Scenario edge weights | All nonnegative |
| Explicit shortest-path cases (including zero-weight, disconnected and same-start/end) | 4/4 passed |
| Random nonnegative directed graph queries | 5,000/5,000 passed |

To repeat the tests:

```bash
python scripts/verify_project.py
```

The supplemental harness is separate from the original academic implementation and does not modify it.

## Limitations and Future Work

- The program is an offline educational simulation, not a live network routing protocol or packet-forwarding system.
- The historical dataset is very small and there is no independent model validation.
- The regression does not use link identity as a feature and assigns identical predicted costs to the two high-traffic links and to the two low-traffic links in this scenario.
- Linear regression can produce negative predictions outside the intended conditions. A production system needs nonnegative delay handling before Dijkstra, appropriate uncertainty estimation and validation.
- The current traffic values and time are hard-coded, rather than collected from real-time telemetry.
- The simulated 97.01% estimated delay reduction must not be generalized to real traffic or operational quality of service.

Future work could add representative link-level telemetry, time-aware validation, per-link predictions, safe latency constraints, predecessor-based path reconstruction and controlled network-simulation experiments.

## Academic Background

- **Author:** Hasan IDRIS
- **University:** Central State University
- **Department:** Mathematics and Computer Science
- **Program:** B.S. in Computer Science
- **Course:** CPS 3316-01 – Computer Networks
- **Instructor:** Dr. Emdad Ahmed
- **Semester:** Spring 2026
- **Project Type:** Semester-Long Research Project
- **Report Date:** April 17, 2026
- **Original Research Topic:** Smart Pathfinding in Computer Networks: A Machine Learning Approach to Dijkstra's Algorithm

## References

- Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2009). *Introduction to Algorithms* (3rd ed.). MIT Press.
- Kurose, J. F., & Ross, K. W. (2021). *Computer Networking: A Top-Down Approach* (8th ed.). Pearson.
- Boutaba, R., et al. (2018). *A comprehensive survey on machine learning for networking: Evolution, applications and research opportunities.* Journal of Internet Services and Applications. https://doi.org/10.1186/s13174-018-0087-2
- Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.

## Copyright and License

**Copyright © 2026 Hasan IDRIS. All Rights Reserved.**

No open-source license is granted for the author's original contributions to this project. Except as permitted by applicable law or the platform's terms, reproduction, modification, distribution, or commercial use of these contributions requires prior written permission from the copyright holder.

Any third-party material remains subject to its respective rights and license terms.

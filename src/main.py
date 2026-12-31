import pandas as pd
from sklearn.linear_model import LinearRegression
import heapq
import io
import warnings

# Hide Sklearn warnings for a cleaner terminal output
warnings.filterwarnings('ignore')

# 1. DATASET (RAD3 Principle: Embedding data into the code for rapid deployment)
csv_data = """Link_ID,Source_Node,Destination_Node,Time_of_Day_Hours,Traffic_Volume_Mbps,Recorded_Delay_ms
LNK-01,Library,Science Building,8.0,450,18
LNK-01,Library,Science Building,12.5,850,55
LNK-01,Library,Science Building,3.0,120,5
LNK-02,Science Building,Engineering Hall,8.5,920,68
LNK-02,Science Building,Engineering Hall,14.0,340,14
LNK-02,Science Building,Engineering Hall,23.0,500,25
LNK-03,Library,Student Center,12.0,880,62
LNK-03,Library,Student Center,18.0,750,45
LNK-03,Library,Student Center,4.0,80,4
LNK-04,Student Center,Engineering Hall,9.0,600,30
LNK-04,Student Center,Engineering Hall,17.0,650,35
LNK-04,Student Center,Engineering Hall,20.0,150,8
LNK-05,Dormitory B,Student Center,19.0,950,75
LNK-05,Dormitory B,Student Center,10.0,400,16
LNK-05,Dormitory B,Student Center,2.0,90,4
"""

print("\n[System] Loading historical network data...")
df = pd.read_csv(io.StringIO(csv_data))

# 2. MACHINE LEARNING (Multiple Linear Regression)
print("[System] Training ML Regression Model...")
X = df[['Time_of_Day_Hours', 'Traffic_Volume_Mbps']]
y = df['Recorded_Delay_ms']

ml_model = LinearRegression()
ml_model.fit(X, y)
print("[System] ML Model Trained Successfully.\n")

# 3. MODIFIED DIJKSTRA'S ALGORITHM
def dijkstra(graph, start, end):
    # (cost, current_node, path)
    queue = [(0, start, [])]
    seen = set()
    
    while queue:
        (cost, node, path) = heapq.heappop(queue)
        
        if node not in seen:
            path = path + [node]
            seen.add(node)
            
            if node == end:
                return cost, path
                
            for next_node, weight in graph.get(node, {}).items():
                if next_node not in seen:
                    heapq.heappush(queue, (cost + weight, next_node, path))
                    
    return float("inf"), []

# 4. USE CASE SCENARIO: Heavy traffic moment at 18:00
current_time = 18.0
high_traffic = 850 # Mbps
low_traffic = 150  # Mbps (Traffic on the alternative path)

print(f"[Alert] Heavy Traffic Detected at {current_time}:00.")

# A) CLASSIC ROUTING (Based on static, physical distances)
# Physically, Library -> Science Building -> Engineering Hall is the shortest path (Cost: 20)
static_graph = {
    'Library': {'Science Building': 10, 'Student Center': 25},
    'Science Building': {'Engineering Hall': 10},
    'Student Center': {'Engineering Hall': 25}
}

static_cost, static_path = dijkstra(static_graph, 'Library', 'Engineering Hall')
print(f"[Routing] Original Static Path: {' -> '.join(static_path)} (Physical Distance: {static_cost})")


# B) AI-ASSISTED ROUTING (Based on delay predictions)
dynamic_graph = {'Library': {}, 'Science Building': {}, 'Student Center': {}}

# The physical short path is currently highly congested (Applying high traffic volume)
delay_short_path = ml_model.predict([[current_time, high_traffic]])[0]
dynamic_graph['Library']['Science Building'] = delay_short_path
dynamic_graph['Science Building']['Engineering Hall'] = delay_short_path

# The physical long path is currently empty (Applying low traffic volume)
delay_alt_path = ml_model.predict([[current_time, low_traffic]])[0]
dynamic_graph['Library']['Student Center'] = delay_alt_path
dynamic_graph['Student Center']['Engineering Hall'] = delay_alt_path

ai_cost, ai_path = dijkstra(dynamic_graph, 'Library', 'Engineering Hall')

print(f"[Routing] AI Optimized Path: {' -> '.join(ai_path)} (Estimated Delay: {ai_cost:.1f}ms)")
print("[Success] Packets routed successfully via optimal path.\n")
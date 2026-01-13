import time
import csv
import psutil
from datetime import datetime
from langchain_core.messages import HumanMessage

# ===== IMPORT DEINES SYSTEMS =====
from Agentystem import graph  

# ===== HARDWARE / CARBON PARAMETER =====
CPU_TDP_W = 18            # MacBook Pro M1 konservativ
CARBON_INTENSITY = 400    # g CO2 / kWh
RUNS_PER_QUERY = 10       # für Paper völlig ausreichend

# ===== RUN FUNCTION =====
def run_query(query, available_agents):
    start = time.time()
    cpu_before = psutil.cpu_percent(interval=None)

    graph.invoke({
        "messages": [HumanMessage(content=query)],
        "original_task": query,
        "available_agents": available_agents.copy()
    })

    duration = time.time() - start
    cpu_after = psutil.cpu_percent(interval=None)
    cpu_avg = (cpu_before + cpu_after) / 2

    energy_wh = (duration * cpu_avg / 100 * CPU_TDP_W) / 3600
    co2_g = energy_wh * CARBON_INTENSITY / 1000

    return duration, cpu_avg, energy_wh, co2_g

# ===== MANUAL QUERY MODE =====
MANUAL_QUERY = input("Paste your query and press Enter:\n")
SETUP = input("Choose setup (supervisor_only / one_agent / three_agents): ").strip()

if SETUP not in AGENT_SETUPS:
    raise ValueError("Invalid setup selected.")

RUNS_PER_QUERY = 10
results = []

print(f"\nRunning experiment for query:\n'{MANUAL_QUERY}'\nSetup: {SETUP}\nRuns: {RUNS_PER_QUERY}\n")

for i in range(RUNS_PER_QUERY):
    duration, cpu, energy, co2 = run_query(
        MANUAL_QUERY,
        AGENT_SETUPS[SETUP]
    )

    results.append({
        "timestamp": datetime.now().isoformat(),
        "setup": SETUP,
        "query": MANUAL_QUERY,
        "run": i + 1,
        "duration_s": round(duration, 4),
        "cpu_percent": round(cpu, 2),
        "energy_wh": round(energy, 6),
        "co2_g": round(co2, 6)
    })

    print(f"Run {i+1}: {duration:.3f}s | {co2:.6f} g CO₂")

# ===== SAVE RESULTS =====
filename = "manual_query_carbon_results.csv"

with open(filename, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    if f.tell() == 0:
        writer.writeheader()
    writer.writerows(results)

print(f"\n✅ Results appended to {filename}")
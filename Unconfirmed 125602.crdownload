"""
YOUR AGENT. Keep this file name and the run(sim) signature: the organisers'
scorer imports agent.py and calls run(sim) on maps you have never seen.

Split your code into more files if you like (kb.py, rules.py, intel.py ...).
Put them in the same folder as this file and import them normally.

from sim import MP, SIZE, manhattan, neighbours   # small helpers you may use


def run(sim):
    percept = sim.reset()

    # Pre-mission intel (see sim.py for the file names):
    #   intel_live.csv, sigint_pings.csv, listening_posts.csv
    #   sim.map_path("intel_live.csv") gives you the path.
    # Training data for your models:
    #   sim.data_path("intel_history.csv"), sim.data_path("ping_calibration.csv")

    while not percept["mission_over"]:
        action = decide(percept)
        percept = sim.step(action)


def decide(percept):
    Look at the percept, update your knowledge base, return one action:
         ("MOVE", "N" | "E" | "S" | "W")
         ("EXTRACT",)
    
    raise NotImplementedError("Write your agent here") 
from sim import MP, SIZE, manhattan, neighbours


def run(sim):
    percept = sim.reset()

    # First experiment: move one cell north
    action = ("MOVE", "N")

    percept = sim.step(action)

    print("Agent's first decision:", action)
    print("New percept:", percept)


def decide(percept):
    return ("MOVE", "N") """
from sim import MP, SIZE, manhattan, neighbours


def run(sim):
    percept = sim.reset()

    # Agent's internal memory
    memory = {
        "visited": set(),
        "observations": {}
    }

    while not percept["mission_over"]:

        # Remember current position
        pos = percept["pos"]
        memory["visited"].add(pos)

        # Remember what the agent observed here
        memory["observations"][pos] = {
            "tremor": percept["tremor"],
            "signal": percept["signal"]
        }

        print("\nCurrent position:", pos)
        print("Visited cells:", memory["visited"])
        print("Observation:", memory["observations"][pos])

        # Temporary decision: move north once
        if percept["actions_left"] == 100:
            action = ("MOVE", "N")
        else:
            break

        percept = sim.step(action)


def decide(percept):
    return ("MOVE", "N")
    

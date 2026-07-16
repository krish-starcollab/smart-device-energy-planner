# Smart Device Energy Planner

An AI-based energy scheduling system that determines the optimal charging plan for a set of priority-weighted devices using Forward State-Space Search and Decision Networks under probabilistic uncertainty.

Built as a mini-project for the Artificial Intelligence course (B.E. Computer Science, SSN College of Engineering).

---

## Problem Statement

In environments where multiple devices share a limited number of charging slots (for example, medical ICU equipment), it is critical to determine which devices to charge at each time step to maximize system-wide reliability. This project models the problem as a classical planning task and solves it using forward search over a discrete state space, with utility evaluated under uncertainty.

---

## Features

- Forward state-space search over a configurable planning horizon
- Expected utility calculation incorporating charging success probability, device priority, battery deficiency cost, and action-switching penalty
- Interactive Streamlit dashboard with configurable system parameters
- Battery evolution charts showing device state across the planning horizon
- Gantt chart timeline of the optimal charging action plan
- Color-coded state-space tree visualization using Graphviz (hierarchical and radial layouts)
- Support for up to 5 configurable devices with custom priority, charge rate, and drain rate

---

## Tech Stack

| Component | Technology |
|---|---|
| Application Framework | Streamlit |
| Visualization | Plotly, Graphviz |
| Data Handling | Pandas |
| Language | Python 3.x |

---

## Project Structure

```
smart-device-energy-planner/
|-- app.py              # Main Streamlit application (UI + planning backend)
|-- energy_planner.py   # Supporting planning utilities
|-- README.md
```

---

## Installation and Setup

**Prerequisites**: Python 3.8 or higher

1. Clone the repository:
   ```bash
   git clone https://github.com/krish-starcollab/smart-device-energy-planner.git
   cd smart-device-energy-planner
   ```

2. Install required packages:
   ```bash
   pip install streamlit plotly pandas graphviz
   ```

3. Run the application:
   ```bash
   streamlit run app.py
   ```

4. Open the browser at `http://localhost:8501`

---

## How It Works

1. The user configures devices (initial battery, priority, charge rate, drain rate) and system parameters (planning horizon, max simultaneous charging slots, charging success probability) from the sidebar.
2. The `PlanningSystem` class enumerates all possible charging action combinations at each time step.
3. A forward search explores the full state-space up to the given horizon.
4. Each terminal plan is evaluated using an Expected Utility function that accounts for:
   - Battery deficiency costs
   - Priority-weighted rewards (battery above 80%)
   - Priority-weighted penalties (battery below 20% or dead)
   - Probabilistic charging failure (`p^H`)
   - Action-switching overhead
5. The plan with the highest expected utility is returned and visualized across four dashboard tabs.

---

## Algorithm Details

- **Search Strategy**: Breadth-first forward state-space search
- **Complexity**: Exponential in horizon length: O(|A|^H) where |A| is the number of action combinations
- **Uncertainty Modelling**: Multiplicative probability of success over the planning horizon using a decision network model

---

## Course Context

- **Subject**: Artificial Intelligence
- **Institution**: SSN College of Engineering, Chennai
- **Program**: B.E. Computer Science Engineering, Third Year

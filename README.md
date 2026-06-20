# ARS Resit — EKF Localisation in a Warehouse Simulation

Extended Kalman Filter (EKF) robot localisation implemented in Python with Pygame.  
Includes an interactive simulation and a headless experiment runner.

---

## Project Structure

```
resit ars/
├── REsit.py               # Interactive simulation (Pygame)
├── resit_expriment.py     # Headless experiment runner (4 experiments)
├── resit-kidnap.py        # Standalone kidnapped-robot experiment
├── results/               # Auto-generated plots (created on first run)
└── README.md
```

---

## Requirements

- Python 3.9+
- A virtual environment (recommended: `kalenv`)

### Install dependencies

```bash
python3 -m venv kalenv
source kalenv/bin/activate        # Windows: kalenv\Scripts\activate
pip install pygame numpy matplotlib
```

---

## How to Run

### 1. Interactive Simulation (`REsit.py`)

Runs a live Pygame window with a differential-drive robot navigating a warehouse maze using EKF localisation.

```bash
source kalenv/bin/activate
python REsit.py
```

**Controls:**

| Key | Action |
|-----|--------|
| `↑` | Move forward |
| `↓` | Move backward |
| `←` | Turn left |
| `→` | Turn right |
| `R` | Reset robot to spawn position and clear EKF state |
| `Q` / `Esc` | Quit |

**What you'll see:**
- Grey circle = robot
- Green trail = true trajectory
- Red trail = EKF estimated trajectory
- Yellow stars = landmarks
- Sensor rays: **red** = wall detected, **blue** = free space, **yellow dot** = hit point
- Bottom-left panel: per-sensor distances (S01–S12), `∞` when nothing detected
- Top-right panel: EKF covariance (uncertainty ellipse)

---

### 2. Experiment Runner (`resit_expriment.py`)

Runs all 4 experiments headlessly and saves plots to `results/`.

```bash
source kalenv/bin/activate
python resit_expriment.py
```

**Experiments:**

| # | Name | What it measures |
|---|------|-----------------|
| 1 | Sensor Noise Sensitivity | How EKF accuracy degrades as sensor noise increases |
| 2 | EKF vs Dead Reckoning | Comparison of localisation error with and without EKF corrections |
| 3 | Landmark Count Effect | How the number of visible landmarks affects EKF accuracy |
| 4 | Covariance Convergence | How quickly EKF uncertainty (det(Σ)) collapses from initial guess |

Output plots are saved to `results/`:
- `exp1_sensor_noise.png`
- `exp2_ekf_vs_dr.png` + `exp2_trajectories.png`
- `exp3_landmark_count.png`
- `exp4_covariance.png` + `exp4_init_uncertainty.png`

---

### 3. Kidnapped Robot Experiment (`resit-kidnap.py`)

Standalone script that simulates two kidnap scenarios and plots recovery behaviour.

```bash
source kalenv/bin/activate
python resit-kidnap.py
```

Output plots saved to `results/`:
- `exp4_kidnap_error.png`
- `exp4_kidnap_trajectories.png`

**Scenarios:**
- **Scenario A**: Robot kidnapped near landmarks → fast EKF recovery
- **Scenario B**: Robot kidnapped away from landmarks → slow/no recovery

---

## Key Concepts

- **EKF (Extended Kalman Filter)**: Predict robot pose from wheel odometry, then correct using landmark range + bearing observations.
- **Dead Reckoning**: Odometry-only estimation — accumulates drift over time without landmark corrections.
- **Covariance Matrix (Σ)**: Represents uncertainty in pose estimate. `det(Σ)` is used as a scalar uncertainty measure.
- **Kidnapped Robot Problem**: Robot is teleported to an unknown location mid-run; tests how well EKF recovers.
- **Landmarks**: Fixed known positions in the map used as reference points for EKF updates.

---

## Environment Details

- **Map size**: 1000 × 700 px
- **Robot radius**: 18 px
- **Sensors**: 12 proximity rays, max range 200 px
- **Landmarks**: 6 fixed positions throughout the warehouse
- **Spawn position**: (820, 600) — deliberately away from all landmarks

---

## Author

Karthik — ARS Resit Assignment

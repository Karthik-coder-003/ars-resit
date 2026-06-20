"""
experiments.py
Automated headless experiments for EKF Localization — ARS Resit Assignment
Runs three experiments and saves plots to results/
"""

import math, random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

Path("results").mkdir(exist_ok=True)

# ── World constants ──────────────────────────────────────────────────────────
WIDTH, HEIGHT   = 1000, 700
CIRCLE_RADIUS   = 18
LINEAR_SPEED    = 80.0
WHEEL_BASE      = 2 * CIRCLE_RADIUS

ALL_LANDMARKS = [
    (500, 180),   # top-centre aisle
    (270, 320),   # left-mid corridor
    (500, 420),   # warehouse centre
    (930, 380),   # right-side corridor
    (240, 610),   # bottom-left open area
    (700, 590),   # bottom-right open area
]

INTERNAL_WALLS = [
    (120,120,300,120),(120,120,120,280),
    (700,80,880,80),  (880,80,880,250),
    (160,370,160,530),(160,530,320,530),
    (620,320,800,320),(800,320,800,480),
    (380,560,380,670),(380,670,540,670),
    (420,100,420,220),(420,100,540,100),
    (560,240,560,360),
    (840,300,840,420),(840,420,960,420),
    (60,580,180,580),(180,580,180,660),
    (660,460,660,570),(660,570,780,570),
    (300,200,300,310),
    (440,480,560,480),
]

BOUNDARY = [
    (0,0,WIDTH,0),(WIDTH,0,WIDTH,HEIGHT),
    (WIDTH,HEIGHT,0,HEIGHT),(0,HEIGHT,0,0),
]

ALL_WALLS = INTERNAL_WALLS + BOUNDARY

# ── Geometry helpers ─────────────────────────────────────────────────────────
def pt_seg_dist(px, py, ax, ay, bx, by):
    dx,dy = bx-ax, by-ay
    lsq   = dx*dx + dy*dy
    if lsq < 1e-10:
        return math.hypot(px-ax, py-ay)
    t  = max(0.0, min(1.0, ((px-ax)*dx + (py-ay)*dy) / lsq))
    return math.hypot(px-(ax+t*dx), py-(ay+t*dy))

def collides(cx, cy):
    return any(pt_seg_dist(cx,cy,*s) < CIRCLE_RADIUS for s in ALL_WALLS)

def resolve(x, y, dx, dy, substeps=10):
    sdx, sdy = dx/substeps, dy/substeps
    nx, ny   = x, y
    for _ in range(substeps):
        tx, ty = nx+sdx, ny+sdy
        if not collides(tx, ty):
            nx, ny = tx, ty
    nx = max(CIRCLE_RADIUS+2, min(WIDTH -CIRCLE_RADIUS-2, nx))
    ny = max(CIRCLE_RADIUS+2, min(HEIGHT-CIRCLE_RADIUS-2, ny))
    return nx, ny

# ── Motion model ─────────────────────────────────────────────────────────────
def motion(x, y, th, v, omega, dt):
    if abs(omega) < 1e-6:
        return x+v*math.cos(th)*dt, y+v*math.sin(th)*dt, th
    r  = v/omega
    xi = x - r*math.sin(th)
    yi = y + r*math.cos(th)
    dth = omega*dt
    return (xi+(x-xi)*math.cos(dth)-(y-yi)*math.sin(dth),
            yi+(x-xi)*math.sin(dth)+(y-yi)*math.cos(dth),
            (th+dth) % (2*math.pi))

def wheel_to_vo(vl, vr):
    return (vr+vl)/2.0, (vr-vl)/WHEEL_BASE

# ── EKF ──────────────────────────────────────────────────────────────────────
def ekf_predict(mu, sigma, v, omega, dt, motion_std):
    x, y, th = mu
    if abs(omega) < 1e-6:
        mu_b = np.array([x+v*math.cos(th)*dt, y+v*math.sin(th)*dt, th])
        G = np.array([[1,0,-v*math.sin(th)*dt],[0,1,v*math.cos(th)*dt],[0,0,1]])
    else:
        r = v/omega
        mu_b = np.array([x-r*math.sin(th)+r*math.sin(th+omega*dt),
                         y+r*math.cos(th)-r*math.cos(th+omega*dt),
                         (th+omega*dt)%(2*math.pi)])
        G = np.array([[1,0,-r*math.cos(th)+r*math.cos(th+omega*dt)],
                      [0,1,-r*math.sin(th)+r*math.sin(th+omega*dt)],[0,0,1]])
    R = np.diag([motion_std**2, motion_std**2, 0.01])
    return mu_b, G @ sigma @ G.T + R

def ekf_update(mu, sigma, obs, landmarks, sensor_std, bearing_std):
    for (lm_idx, zd, zb) in obs:
        lx, ly   = landmarks[lm_idx]
        x, y, th = mu
        ed = math.hypot(lx-x, ly-y)
        if ed < 1e-6:
            continue
        eb = math.atan2(ly-y, lx-x) - th
        C  = np.array([[-(lx-x)/ed, -(ly-y)/ed, 0],
                       [ (ly-y)/ed**2, -(lx-x)/ed**2, -1]])
        Q  = np.diag([sensor_std**2, bearing_std**2])
        K  = sigma @ C.T @ np.linalg.inv(C @ sigma @ C.T + Q)
        inn = np.array([zd - ed, zb - eb])
        inn[1] = (inn[1]+math.pi) % (2*math.pi) - math.pi
        mu    = mu + K @ inn
        sigma = (np.eye(3) - K @ C) @ sigma
    return mu, sigma

def get_obs(rx, ry, rth, landmarks, lm_range, sensor_std, bearing_std, rng):
    obs = []
    for i, (lx, ly) in enumerate(landmarks):
        d = math.hypot(lx-rx, ly-ry)
        if d <= lm_range:
            obs.append((i,
                        d + rng.gauss(0, sensor_std),
                        math.atan2(ly-ry, lx-rx) - rth + rng.gauss(0, bearing_std)))
    return obs

# ── Fixed waypoint path (robot follows autonomously) ─────────────────────────
WAYPOINTS = [
    (500,400),(200,400),(200,200),(500,200),
    (800,200),(800,400),(500,400),(500,600),
    (200,600),(200,400),(500,400),
]

def run_simulation(steps=2000, dt=1/60,
                   sensor_std=5.0, bearing_std=0.05,
                   motion_std=2.0, lm_range=220,
                   landmarks=None, use_correction=True,
                   seed=42):
    """
    Run one headless EKF episode.
    Returns: list of (true_x, true_y), list of (est_x, est_y), list of errors
    """
    if landmarks is None:
        landmarks = ALL_LANDMARKS
    rng = random.Random(seed)

    rx, ry, rth = 500.0, 400.0, 0.0
    mu    = np.array([rx, ry, rth])
    sigma = np.eye(3) * 100.0

    wp_idx  = 0
    true_tr, est_tr, errors = [], [], []

    for step in range(steps):
        # Navigate toward next waypoint
        tx, ty = WAYPOINTS[wp_idx % len(WAYPOINTS)]
        dx_wp  = tx - rx
        dy_wp  = ty - ry
        dist_wp = math.hypot(dx_wp, dy_wp)

        if dist_wp < 20:
            wp_idx += 1
            tx, ty = WAYPOINTS[wp_idx % len(WAYPOINTS)]
            dx_wp  = tx - rx
            dy_wp  = ty - ry

        target_th = math.atan2(dy_wp, dx_wp)
        angle_diff = (target_th - rth + math.pi) % (2*math.pi) - math.pi

        vl = LINEAR_SPEED * (1 - max(0, angle_diff) * 0.8)
        vr = LINEAR_SPEED * (1 + min(0, angle_diff) * 0.8)
        vl = max(-LINEAR_SPEED, min(LINEAR_SPEED, vl))
        vr = max(-LINEAR_SPEED, min(LINEAR_SPEED, vr))

        v, omega = wheel_to_vo(vl, vr)

        nx, ny, nth = motion(rx, ry, rth, v, omega, dt)
        rx, ry = resolve(rx, ry, nx-rx, ny-ry)
        rth = nth

        mu, sigma = ekf_predict(mu, sigma, v, omega, dt, motion_std)

        if use_correction:
            obs = get_obs(rx, ry, rth, landmarks, lm_range, sensor_std, bearing_std, rng)
            if obs:
                mu, sigma = ekf_update(mu, sigma, obs, landmarks, sensor_std, bearing_std)

        err = math.hypot(rx - mu[0], ry - mu[1])
        true_tr.append((rx, ry))
        est_tr.append((mu[0], mu[1]))
        errors.append(err)

    return true_tr, est_tr, errors


# ════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 — Effect of Sensor Noise on Localization Error
# ════════════════════════════════════════════════════════════════════════════
def experiment_1():
    print("Running Experiment 1: Sensor Noise vs Localization Error...")
    noise_levels = [1.0, 3.0, 5.0, 10.0, 15.0, 20.0]
    mean_errors, std_errors = [], []

    for noise in noise_levels:
        _, _, errors = run_simulation(sensor_std=noise, seed=42)
        mean_errors.append(np.mean(errors))
        std_errors.append(np.std(errors))
        print(f"  σ_sensor={noise:.1f}  → mean error={mean_errors[-1]:.2f} px")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(noise_levels, mean_errors, yerr=std_errors,
                fmt='o-', color='steelblue', linewidth=2,
                capsize=5, capthick=2, label='Mean ± Std localization error')
    ax.fill_between(noise_levels,
                    np.array(mean_errors)-np.array(std_errors),
                    np.array(mean_errors)+np.array(std_errors),
                    alpha=0.2, color='steelblue')
    ax.set_xlabel('Sensor Range Noise Std (σ_sensor, pixels)', fontsize=12)
    ax.set_ylabel('Localization Error (pixels)', fontsize=12)
    ax.set_title('Experiment 1 — Effect of Sensor Noise on EKF Localization Error', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig('results/exp1_sensor_noise.png', dpi=150)
    plt.close()
    print("  Saved: results/exp1_sensor_noise.png\n")
    return noise_levels, mean_errors


# ════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 — EKF (with correction) vs Dead Reckoning (no correction)
# ════════════════════════════════════════════════════════════════════════════
def experiment_2():
    print("Running Experiment 2: EKF vs Dead Reckoning...")
    _, _, errors_ekf = run_simulation(use_correction=True,  seed=42)
    _, _, errors_dr  = run_simulation(use_correction=False, seed=42)

    steps = np.arange(len(errors_ekf))
    time  = steps / 60.0  # convert steps to seconds

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(time, errors_ekf, color='steelblue', linewidth=1.5,
            label='EKF Localization (predict + correct)')
    ax.plot(time, errors_dr,  color='tomato',    linewidth=1.5,
            label='Dead Reckoning (predict only)')

    ax.axhline(np.mean(errors_ekf), color='steelblue', linestyle='--',
               linewidth=1.2, alpha=0.7, label=f'EKF mean={np.mean(errors_ekf):.1f} px')
    ax.axhline(np.mean(errors_dr),  color='tomato',    linestyle='--',
               linewidth=1.2, alpha=0.7, label=f'Dead Reck. mean={np.mean(errors_dr):.1f} px')

    ax.set_xlabel('Simulation Time (seconds)', fontsize=12)
    ax.set_ylabel('Localization Error (pixels)', fontsize=12)
    ax.set_title('Experiment 2 — EKF Correction vs Dead Reckoning', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig('results/exp2_ekf_vs_dr.png', dpi=150)
    plt.close()
    print(f"  EKF mean error      : {np.mean(errors_ekf):.2f} px")
    print(f"  Dead Reck mean error: {np.mean(errors_dr):.2f} px")
    print("  Saved: results/exp2_ekf_vs_dr.png\n")

    # Also save trajectory comparison
    true_tr, est_ekf, _ = run_simulation(use_correction=True,  seed=42, steps=1200)
    _,       est_dr,  _ = run_simulation(use_correction=False, seed=42, steps=1200)

    fig2, ax2 = plt.subplots(figsize=(9, 6))
    ax2.set_xlim(0, WIDTH); ax2.set_ylim(HEIGHT, 0)
    for (wx1,wy1,wx2,wy2) in INTERNAL_WALLS:
        ax2.plot([wx1,wx2],[wy1,wy2], 'k-', linewidth=3)
    for (lx,ly) in ALL_LANDMARKS:
        ax2.plot(lx, ly, 'y*', markersize=10)

    tx = [p[0] for p in true_tr];  ty = [p[1] for p in true_tr]
    ex = [p[0] for p in est_ekf];  ey = [p[1] for p in est_ekf]
    dx = [p[0] for p in est_dr];   dy = [p[1] for p in est_dr]

    ax2.plot(tx, ty,  color='gray',      linewidth=1.5, label='True trajectory')
    ax2.plot(ex, ey,  color='steelblue', linewidth=1.5, linestyle='--', label='EKF estimate')
    ax2.plot(dx, dy,  color='tomato',    linewidth=1.5, linestyle=':', label='Dead Reckoning')

    ax2.set_title('Experiment 2 — Trajectories', fontsize=13)
    ax2.legend(fontsize=10); ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('X (pixels)'); ax2.set_ylabel('Y (pixels)')
    plt.tight_layout()
    plt.savefig('results/exp2_trajectories.png', dpi=150)
    plt.close()
    print("  Saved: results/exp2_trajectories.png\n")


# ════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3 — Effect of Number of Landmarks
# ════════════════════════════════════════════════════════════════════════════
def experiment_3():
    print("Running Experiment 3: Number of Landmarks vs Localization Error...")
    counts = [1, 2, 3, 4, 5, 6]   # capped at len(ALL_LANDMARKS)
    mean_errors, std_errors = [], []

    for n in counts:
        subset = ALL_LANDMARKS[:n]
        # Average over 3 seeds for reliability
        seed_errors = []
        for seed in [42, 99, 137]:
            _, _, errors = run_simulation(landmarks=subset, seed=seed)
            seed_errors.append(np.mean(errors))
        mean_errors.append(np.mean(seed_errors))
        std_errors.append(np.std(seed_errors))
        print(f"  landmarks={n}  → mean error={mean_errors[-1]:.2f} px")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(counts, mean_errors, yerr=std_errors,
           color='mediumseagreen', edgecolor='black',
           capsize=5, alpha=0.85, label='Mean localization error')
    ax.set_xticks(counts)
    ax.set_xlabel('Number of Landmarks', fontsize=12)
    ax.set_ylabel('Mean Localization Error (pixels)', fontsize=12)
    ax.set_title('Experiment 3 — Effect of Landmark Count on EKF Accuracy', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, axis='y', alpha=0.35)
    plt.tight_layout()
    plt.savefig('results/exp3_landmark_count.png', dpi=150)
    plt.close()
    print("  Saved: results/exp3_landmark_count.png\n")


# ════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ════════════════════════════════════════════════════════════════════════════
def print_summary():
    print("=" * 55)
    print("SUMMARY — baseline configuration")
    print("=" * 55)
    _, _, errors = run_simulation(seed=42)
    print(f"  Mean error   : {np.mean(errors):.2f} px")
    print(f"  Std  error   : {np.std(errors):.2f} px")
    print(f"  Max  error   : {np.max(errors):.2f} px")
    print(f"  Median error : {np.median(errors):.2f} px")
    print("=" * 55)


# ════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 4 — Covariance Convergence
# ════════════════════════════════════════════════════════════════════════════
def _exp4_get_obs(rx, ry, rth, lm_range, sstd, bstd, rng):
    obs = []
    for i, (lx, ly) in enumerate(ALL_LANDMARKS):
        d = math.hypot(lx-rx, ly-ry)
        if d <= lm_range:
            obs.append((i, d + rng.gauss(0, sstd),
                        math.atan2(ly-ry, lx-rx) - rth + rng.gauss(0, bstd)))
    return obs

def _exp4_ekf_update(mu, sigma, obs, sstd=5.0, bstd=0.05):
    for (i, zd, zb) in obs:
        lx, ly = ALL_LANDMARKS[i]; x, y, th = mu
        ed = math.hypot(lx-x, ly-y)
        if ed < 1e-6: continue
        eb = math.atan2(ly-y, lx-x) - th
        C = np.array([[-(lx-x)/ed, -(ly-y)/ed, 0],
                      [(ly-y)/ed**2, -(lx-x)/ed**2, -1]])
        Q = np.diag([sstd**2, bstd**2])
        K = sigma @ C.T @ np.linalg.inv(C @ sigma @ C.T + Q)
        inn = np.array([zd-ed, zb-eb])
        inn[1] = (inn[1]+math.pi) % (2*math.pi) - math.pi
        mu = mu + K @ inn; sigma = (np.eye(3) - K @ C) @ sigma
    return mu, sigma

def _exp4_run(lm_range=220, mstd=2.0, sstd=5.0, bstd=0.05, steps=2000, seed=42, init_std=200.0):
    rng = random.Random(seed)
    rx, ry, rth = 500.0, 400.0, 0.0
    mu = np.array([rx, ry, rth])
    sigma = np.eye(3) * init_std
    initial_det = np.linalg.det(sigma)
    wp = 0
    det_history, err_history, obs_history = [], [], []

    for step in range(steps):
        vl, vr, wp = _exp4_nav(rx, ry, rth, wp)
        v, omega = wheel_to_vo(vl, vr)
        nx, ny, nth = motion(rx, ry, rth, v, omega, 1/60)
        rx, ry = resolve(rx, ry, nx-rx, ny-ry); rth = nth

        mu, sigma = ekf_predict(mu, sigma, v, omega, 1/60, mstd)
        obs = _exp4_get_obs(rx, ry, rth, lm_range, sstd, bstd, rng)
        if obs:
            mu, sigma = _exp4_ekf_update(mu, sigma, obs, sstd, bstd)

        det_history.append(np.linalg.det(sigma))
        err_history.append(math.hypot(rx-mu[0], ry-mu[1]))
        obs_history.append(len(obs))

    return det_history, err_history, obs_history, initial_det

def _exp4_nav(rx, ry, rth, wp_idx):
    tx, ty = WAYPOINTS[wp_idx % len(WAYPOINTS)]
    if math.hypot(tx-rx, ty-ry) < 20:
        wp_idx += 1; tx, ty = WAYPOINTS[wp_idx % len(WAYPOINTS)]
    ang = (math.atan2(ty-ry, tx-rx) - rth + math.pi) % (2*math.pi) - math.pi
    vl = max(-LINEAR_SPEED, min(LINEAR_SPEED, LINEAR_SPEED*(1 - max(0, ang)*0.8)))
    vr = max(-LINEAR_SPEED, min(LINEAR_SPEED, LINEAR_SPEED*(1 + min(0, ang)*0.8)))
    return vl, vr, wp_idx

def experiment_4():
    print("Running Experiment 4: Covariance Convergence...")
    det_hist, err_hist, obs_hist, init_det = _exp4_run(steps=2000)
    time = np.arange(len(det_hist)) / 60.0

    # Figure 1: det(Sigma) + error + observations
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    ax1 = axes[0]
    ax1.plot(time, det_hist, color='mediumpurple', linewidth=1.5)
    ax1.set_ylabel('det(Σ)', fontsize=11)
    ax1.set_title('Experiment 4 — EKF Covariance Convergence', fontsize=13, fontweight='bold')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.35)
    ax1.annotate('High initial\nuncertainty', xy=(0, det_hist[0]),
                 xytext=(3, det_hist[0]*0.5),
                 arrowprops=dict(arrowstyle='->', color='black'), fontsize=9)

    thresh = det_hist[0] * 0.01
    conv_step = next((i for i, d in enumerate(det_hist) if d < thresh), None)
    if conv_step:
        ax1.axvline(conv_step/60, color='tomato', linestyle='--',
                    label=f'99% reduction at t={conv_step/60:.1f}s')
        ax1.legend(fontsize=9)

    ax2 = axes[1]
    ax2.plot(time, err_hist, color='steelblue', linewidth=1.2, alpha=0.8)
    window = 60
    roll = np.convolve(err_hist, np.ones(window)/window, mode='same')
    ax2.plot(time, roll, color='steelblue', linewidth=2.5, label=f'Rolling mean ({window} steps)')
    ax2.set_ylabel('Localization Error (px)', fontsize=11)
    ax2.grid(True, alpha=0.35); ax2.legend(fontsize=9)

    ax3 = axes[2]
    ax3.fill_between(time, obs_hist, alpha=0.5, color='mediumseagreen', label='Landmarks visible')
    ax3.set_ylabel('Landmarks observed', fontsize=11)
    ax3.set_xlabel('Simulation Time (seconds)', fontsize=11)
    ax3.set_yticks(range(0, len(ALL_LANDMARKS)+1))
    ax3.grid(True, alpha=0.35); ax3.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('results/exp4_covariance.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Figure 2: different initial uncertainties
    print("  Running with different initial uncertainties...")
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    init_sigmas = [10.0, 50.0, 100.0, 200.0]
    colors = ['steelblue', 'mediumseagreen', 'orange', 'tomato']

    for init_std, color in zip(init_sigmas, colors):
        det_h, err_h, _, _ = _exp4_run(steps=1200, seed=42, init_std=init_std)
        t = np.arange(len(det_h)) / 60
        axes2[0].plot(t, det_h, color=color, linewidth=1.5, label=f'σ₀={init_std}')
        axes2[1].plot(t, err_h, color=color, linewidth=1.5, label=f'σ₀={init_std}')

    axes2[0].set_yscale('log')
    axes2[0].set_xlabel('Time (s)', fontsize=11)
    axes2[0].set_ylabel('det(Σ) — log scale', fontsize=11)
    axes2[0].set_title('Covariance convergence\nfor different initial uncertainties', fontsize=11)
    axes2[0].legend(fontsize=9); axes2[0].grid(True, alpha=0.3)

    axes2[1].set_xlabel('Time (s)', fontsize=11)
    axes2[1].set_ylabel('Localization Error (px)', fontsize=11)
    axes2[1].set_title('Localization error\nfor different initial uncertainties', fontsize=11)
    axes2[1].legend(fontsize=9); axes2[1].grid(True, alpha=0.3)

    plt.suptitle('Experiment 4 — Effect of Initial Uncertainty on EKF Convergence',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/exp4_init_uncertainty.png', dpi=150, bbox_inches='tight')
    plt.close()

    final_det = det_hist[-1]
    reduction = init_det / final_det if final_det > 0 else float('inf')
    print(f"  Initial det(Sigma)  : {init_det:.2e}")
    print(f"  Final   det(Sigma)  : {final_det:.2e}")
    print(f"  Reduction factor    : {reduction:.1f}x")
    if conv_step:
        print(f"  99% convergence at  : {conv_step/60:.1f} seconds")
    print("  Saved: results/exp4_covariance.png")
    print("  Saved: results/exp4_init_uncertainty.png\n")


# ════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 5 — Effect of Motion Noise on Localization Error
# ════════════════════════════════════════════════════════════════════════════
def experiment_5():
    print("Running Experiment 5: Motion Noise vs Localization Error...")
    motion_levels = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    mean_errors, std_errors = [], []

    for mstd in motion_levels:
        seed_errors = []
        for seed in [42, 99, 137]:
            _, _, errors = run_simulation(motion_std=mstd, seed=seed)
            seed_errors.append(np.mean(errors))
        mean_errors.append(np.mean(seed_errors))
        std_errors.append(np.std(seed_errors))
        print(f"  σ_motion={mstd:5.1f}  → mean error={mean_errors[-1]:.2f} px")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: error bar chart
    ax = axes[0]
    ax.bar(range(len(motion_levels)), mean_errors, yerr=std_errors,
           color='coral', edgecolor='black', capsize=5, alpha=0.85,
           label='Mean localization error')
    ax.set_xticks(range(len(motion_levels)))
    ax.set_xticklabels([str(m) for m in motion_levels])
    ax.set_xlabel('Motion Noise Std (σ_motion, pixels/step)', fontsize=11)
    ax.set_ylabel('Mean Localization Error (pixels)', fontsize=11)
    ax.set_title('Error vs Motion Noise Level', fontsize=12)
    ax.legend(fontsize=10); ax.grid(True, axis='y', alpha=0.35)

    # Right: time-series for low / baseline / high
    ax2 = axes[1]
    highlight = [(0.5, 'mediumseagreen', 'low noise σ=0.5'),
                 (2.0, 'steelblue',      'baseline σ=2.0'),
                 (16.0, 'tomato',        'high noise σ=16.0')]
    for mstd, color, label in highlight:
        _, _, errors = run_simulation(motion_std=mstd, seed=42)
        time_ax = np.arange(len(errors)) / 60.0
        ax2.plot(time_ax, errors, color=color, linewidth=1.4, label=label)
    ax2.set_xlabel('Simulation Time (seconds)', fontsize=11)
    ax2.set_ylabel('Localization Error (pixels)', fontsize=11)
    ax2.set_title('Error over Time at Selected Noise Levels', fontsize=12)
    ax2.legend(fontsize=10); ax2.grid(True, alpha=0.35)

    plt.suptitle('Experiment 5 — Effect of Motion Noise on EKF Localization',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/exp5_motion_noise.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Lowest noise  σ=0.5  → {mean_errors[0]:.2f} px")
    print(f"  Baseline      σ=2.0  → {mean_errors[2]:.2f} px")
    print(f"  Highest noise σ=16.0 → {mean_errors[-1]:.2f} px")
    print("  Saved: results/exp5_motion_noise.png\n")
    return motion_levels, mean_errors


if __name__ == "__main__":
    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()
    experiment_5()
    print_summary()
    print("\nAll experiments complete. Plots saved to results/")

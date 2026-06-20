"""
Experiment 4 — Kidnapped Robot Problem (standalone, redesigned)
"""
import math, random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path
Path("results").mkdir(exist_ok=True)

# ── constants (same as experiments.py) ──────────────────────────────────────
WIDTH, HEIGHT = 1000, 700
CIRCLE_RADIUS = 18
LINEAR_SPEED  = 80.0
WHEEL_BASE    = 2 * CIRCLE_RADIUS
DT            = 1/60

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
BOUNDARY = [(0,0,WIDTH,0),(WIDTH,0,WIDTH,HEIGHT),(WIDTH,HEIGHT,0,HEIGHT),(0,HEIGHT,0,0)]
ALL_WALLS = INTERNAL_WALLS + BOUNDARY

WAYPOINTS = [
    (500,400),(200,400),(200,200),(500,200),
    (800,200),(800,400),(500,400),(500,600),
    (200,600),(200,400),(500,400),
]

# ── helpers ──────────────────────────────────────────────────────────────────
def pt_seg_dist(px,py,ax,ay,bx,by):
    dx,dy=bx-ax,by-ay; lsq=dx*dx+dy*dy
    if lsq<1e-10: return math.hypot(px-ax,py-ay)
    t=max(0,min(1,((px-ax)*dx+(py-ay)*dy)/lsq))
    return math.hypot(px-(ax+t*dx), py-(ay+t*dy))

def collides(cx,cy):
    return any(pt_seg_dist(cx,cy,*s)<CIRCLE_RADIUS for s in ALL_WALLS)

def resolve(x,y,dx,dy,n=10):
    sdx,sdy=dx/n,dy/n; nx,ny=x,y
    for _ in range(n):
        tx,ty=nx+sdx,ny+sdy
        if not collides(tx,ty): nx,ny=tx,ty
    return (max(CIRCLE_RADIUS+2,min(WIDTH-CIRCLE_RADIUS-2,nx)),
            max(CIRCLE_RADIUS+2,min(HEIGHT-CIRCLE_RADIUS-2,ny)))

def motion(x,y,th,v,w,dt):
    if abs(w)<1e-6: return x+v*math.cos(th)*dt, y+v*math.sin(th)*dt, th
    r=v/w; xi=x-r*math.sin(th); yi=y+r*math.cos(th); dth=w*dt
    return (xi+(x-xi)*math.cos(dth)-(y-yi)*math.sin(dth),
            yi+(x-xi)*math.sin(dth)+(y-yi)*math.cos(dth),
            (th+dth)%(2*math.pi))

def wv(vl,vr): return (vr+vl)/2,(vr-vl)/WHEEL_BASE

def nav(rx,ry,rth,wp_idx):
    tx,ty=WAYPOINTS[wp_idx%len(WAYPOINTS)]
    if math.hypot(tx-rx,ty-ry)<20:
        wp_idx+=1; tx,ty=WAYPOINTS[wp_idx%len(WAYPOINTS)]
    ang=(math.atan2(ty-ry,tx-rx)-rth+math.pi)%(2*math.pi)-math.pi
    vl=max(-LINEAR_SPEED,min(LINEAR_SPEED,LINEAR_SPEED*(1-max(0,ang)*0.8)))
    vr=max(-LINEAR_SPEED,min(LINEAR_SPEED,LINEAR_SPEED*(1+min(0,ang)*0.8)))
    return vl,vr,wp_idx

def ekf_predict(mu,sigma,v,w,dt,mstd=2.0):
    x,y,th=mu
    if abs(w)<1e-6:
        mb=np.array([x+v*math.cos(th)*dt,y+v*math.sin(th)*dt,th])
        G=np.array([[1,0,-v*math.sin(th)*dt],[0,1,v*math.cos(th)*dt],[0,0,1]])
    else:
        r=v/w
        mb=np.array([x-r*math.sin(th)+r*math.sin(th+w*dt),
                     y+r*math.cos(th)-r*math.cos(th+w*dt),(th+w*dt)%(2*math.pi)])
        G=np.array([[1,0,-r*math.cos(th)+r*math.cos(th+w*dt)],
                    [0,1,-r*math.sin(th)+r*math.sin(th+w*dt)],[0,0,1]])
    R=np.diag([mstd**2,mstd**2,0.01])
    return mb, G@sigma@G.T+R

def ekf_update(mu,sigma,obs,lms,sstd=5.0,bstd=0.05):
    for(i,zd,zb) in obs:
        lx,ly=lms[i]; x,y,th=mu
        ed=math.hypot(lx-x,ly-y)
        if ed<1e-6: continue
        eb=math.atan2(ly-y,lx-x)-th
        C=np.array([[-(lx-x)/ed,-(ly-y)/ed,0],[(ly-y)/ed**2,-(lx-x)/ed**2,-1]])
        Q=np.diag([sstd**2,bstd**2])
        K=sigma@C.T@np.linalg.inv(C@sigma@C.T+Q)
        inn=np.array([zd-ed,zb-eb]); inn[1]=(inn[1]+math.pi)%(2*math.pi)-math.pi
        mu=mu+K@inn; sigma=(np.eye(3)-K@C)@sigma
    return mu,sigma

def get_obs(rx,ry,rth,lms,lm_range,sstd,bstd,rng):
    obs=[]
    for i,(lx,ly) in enumerate(lms):
        d=math.hypot(lx-rx,ly-ry)
        if d<=lm_range:
            obs.append((i, d+rng.gauss(0,sstd),
                        math.atan2(ly-ry,lx-rx)-rth+rng.gauss(0,bstd)))
    return obs

# ── Simulation ───────────────────────────────────────────────────────────────
def run(kidnap_pos, lm_range=220, seed=42,
        steps_before=800, steps_after=1400):

    rng=random.Random(seed)
    rx,ry,rth=500.0,400.0,0.0
    mu=np.array([rx,ry,rth]); sigma=np.eye(3)*100.0
    wp=0

    true_x,true_y=[],[]
    est_x, est_y =[],[]
    errs=[]; obs_per_step=[]

    for step in range(steps_before+steps_after):
        kidnapped = (step==steps_before)
        if kidnapped:
            rx,ry,rth=kidnap_pos[0],kidnap_pos[1],0.0

        vl,vr,wp=nav(rx,ry,rth,wp)
        v,omega=wv(vl,vr)
        nx,ny,nth=motion(rx,ry,rth,v,omega,DT)
        rx,ry=resolve(rx,ry,nx-rx,ny-ry); rth=nth

        mu,sigma=ekf_predict(mu,sigma,v,omega,DT)
        obs=get_obs(rx,ry,rth,ALL_LANDMARKS,lm_range,5.0,0.05,rng)
        obs_per_step.append(len(obs))
        if obs:
            mu,sigma=ekf_update(mu,sigma,obs,ALL_LANDMARKS)

        true_x.append(rx); true_y.append(ry)
        est_x.append(mu[0]); est_y.append(mu[1])
        errs.append(math.hypot(rx-mu[0],ry-mu[1]))

    return true_x,true_y,est_x,est_y,errs,obs_per_step,steps_before

# ── Two scenarios ─────────────────────────────────────────────────────────────
# Scenario A: kidnap to landmark-rich area (fast recovery)
# Scenario B: kidnap to landmark-sparse area (slow / no recovery)
KIDNAP_A = (800.0, 580.0)   # near L4 + L5 corners — many landmarks visible
KIDNAP_B = (450.0, 260.0)   # middle open area, poor coverage at lm_range=120
LM_RANGE_B = 120            # restrict range so recovery is slow

txA,tyA,exA,eyA,errA,obsA,ks = run(KIDNAP_A, lm_range=220, seed=42)
txB,tyB,exB,eyB,errB,obsB,_  = run(KIDNAP_B, lm_range=LM_RANGE_B, seed=42)

time_axis = np.arange(len(errA))/60.0

# ── Figure 1: Error over time (side-by-side) ─────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(13,5), sharey=False)

for ax, errs, title, color_after in zip(
        axes,
        [errA, errB],
        ['Scenario A — Kidnap near landmarks\n(fast recovery)',
         'Scenario B — Kidnap away from landmarks\n(slow/no recovery)'],
        ['mediumseagreen','tomato']):

    ax.plot(time_axis[:ks], errs[:ks],
            color='steelblue', linewidth=1.2, label='Before kidnap')
    ax.plot(time_axis[ks:], errs[ks:],
            color=color_after, linewidth=1.2, label='After kidnap')
    ax.axvline(ks/60, color='black', linestyle='--',
               linewidth=2, label='Kidnap event')

    # annotate spike
    peak_idx = ks + int(np.argmax(errs[ks:]))
    ax.annotate(f'Peak: {errs[peak_idx]:.0f} px',
                xy=(peak_idx/60, errs[peak_idx]),
                xytext=(peak_idx/60+2, errs[peak_idx]+20),
                arrowprops=dict(arrowstyle='->', color='black'),
                fontsize=9, color='black')

    ax.set_xlabel('Time (seconds)', fontsize=11)
    ax.set_ylabel('Localization Error (pixels)', fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

plt.suptitle('Experiment 4 — Kidnapped Robot Problem', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('results/exp4_kidnap_error.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: exp4_kidnap_error.png")

# ── Figure 2: Trajectories ────────────────────────────────────────────────────
fig, axes = plt.subplots(1,2, figsize=(13,6))

for ax, (tx,ty,ex,ey,kp,lr), title in zip(
        axes,
        [(txA,tyA,exA,eyA,KIDNAP_A,220),
         (txB,tyB,exB,eyB,KIDNAP_B,LM_RANGE_B)],
        ['Scenario A — Near landmarks', 'Scenario B — Away from landmarks']):

    ax.set_xlim(0,WIDTH); ax.set_ylim(HEIGHT,0)
    ax.set_facecolor('#2a2a2a')

    # walls
    for(wx1,wy1,wx2,wy2) in INTERNAL_WALLS:
        ax.plot([wx1,wx2],[wy1,wy2],'-',color='#c8a050',linewidth=3)
    ax.plot([0,WIDTH,WIDTH,0,0],[0,0,HEIGHT,HEIGHT,0],'-',color='#c8a050',linewidth=2)

    # landmarks
    for(lx,ly) in ALL_LANDMARKS:
        ax.plot(lx,ly,'y*',markersize=10,zorder=5)

    # true trajectory: break at kidnap so no jump line
    ax.plot(tx[:ks], ty[:ks], color='#aaaaaa', linewidth=1.5, label='True (before)')
    ax.plot(tx[ks:], ty[ks:], color='white',   linewidth=1.5, label='True (after)')

    # EKF estimate: break at kidnap
    ax.plot(ex[:ks], ey[:ks], color='steelblue',    linewidth=1.5,
            linestyle='--', label='EKF (before)')
    ax.plot(ex[ks:], ey[ks:], color='mediumseagreen' if lr==220 else 'tomato',
            linewidth=1.5, linestyle='--', label='EKF (after)')

    # mark start and kidnap
    ax.plot(500,400,'go',markersize=10,zorder=6, label='Start')
    ax.plot(kp[0],kp[1],'r*',markersize=18,zorder=7, label='Kidnap point')

    ax.set_title(title, fontsize=11, color='white')
    ax.tick_params(colors='white'); ax.set_xlabel('X',color='white'); ax.set_ylabel('Y',color='white')
    for sp in ax.spines.values(): sp.set_color('white')
    ax.legend(fontsize=8, loc='lower right',
              facecolor='#333333', labelcolor='white')

plt.suptitle('Experiment 4 — Robot Trajectories', fontsize=13, fontweight='bold', color='white')
fig.patch.set_facecolor('#1e1e1e')
plt.tight_layout()
plt.savefig('results/exp4_kidnap_trajectories.png', dpi=150, bbox_inches='tight',
            facecolor='#1e1e1e')
plt.close()
print("Saved: exp4_kidnap_trajectories.png")

# ── Stats ─────────────────────────────────────────────────────────────────────
print(f"\nScenario A (lm_range={220}px):")
print(f"  Before kidnap mean: {np.mean(errA[:ks]):.1f} px")
print(f"  After  kidnap peak: {np.max(errA[ks:]):.1f} px")
print(f"  After  kidnap mean: {np.mean(errA[ks:]):.1f} px")

print(f"\nScenario B (lm_range={LM_RANGE_B}px):")
print(f"  Before kidnap mean: {np.mean(errB[:ks]):.1f} px")
print(f"  After  kidnap peak: {np.max(errB[ks:]):.1f} px")
print(f"  After  kidnap mean: {np.mean(errB[ks:]):.1f} px")
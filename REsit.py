import pygame, sys, math, random
import numpy as np

pygame.init()
WIDTH, HEIGHT = 1000, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("ARS Resit - EKF Localization - Warehouse")

RED=(220,60,60); WHITE=(255,255,255); BLACK=(0,0,0); GRAY=(180,180,180)
BLUE=(50,130,230); GREEN=(50,200,80); ORANGE=(255,165,0); YELLOW=(240,210,0)
DARK_BG=(28,32,38)
WALL_COLOR=(72,100,128)       # steel-blue industrial walls
WALL_BORDER=(40,60,80)

CIRCLE_RADIUS=18; LINEAR_SPEED=80.0
NUM_SENSORS=12; SENSOR_ANGLE_STEP=2*math.pi/NUM_SENSORS; MAX_SENSOR_DISTANCE=200
font_small=pygame.font.SysFont(None,16); font_med=pygame.font.SysFont(None,22)
font_uni=pygame.font.SysFont("arialunicode",15)

INTERNAL_WALLS = [
    (120,120,300,120),(120,120,120,280),   # L1 top-left shelf
    (700,80,880,80),  (880,80,880,250),    # L2 top-right rack
    (160,370,160,530),(160,530,320,530),   # L3 mid-left pallet
    (620,320,800,320),(800,320,800,480),   # L4 mid-right rack
    (380,560,380,670),(380,670,540,670),   # L5 bottom-centre obstacle
    (420,100,420,220),(420,100,540,100),   # L6 top-centre pillar
    (560,240,560,360),                     # L7 vertical divider centre
    (840,300,840,420),(840,420,960,420),   # L8 right-mid rack
    (60,580,180,580),(180,580,180,660),    # L9 bottom-left shelf
    (660,460,660,570),(660,570,780,570),   # L10 bottom-right rack
    (300,200,300,310),                     # L11 mid-left vertical
    (440,480,560,480),                     # L12 short horizontal bar
]

# 6 landmarks placed in open floor areas — well away from all walls (>70 px)
LANDMARKS = [
    (500, 180),   # top-centre aisle
    (270, 320),   # left-mid corridor
    (500, 420),   # warehouse centre
    (930, 380),   # right-side corridor
    (240, 610),   # bottom-left open area
    (700, 590),   # bottom-right open area
]

LANDMARKS_RANGE   = 220
MOTION_NOISE_STD  = 2.0
SENSOR_NOISE_STD  = 5.0
BEARING_NOISE_STD = 0.05
LANDMARK_RADIUS   = 12        # bigger landmark dots

ALL_WALL_SEGMENTS = None
def get_wall_segments():
    global ALL_WALL_SEGMENTS
    if ALL_WALL_SEGMENTS is None:
        ALL_WALL_SEGMENTS = list(INTERNAL_WALLS)+[
            (0,0,WIDTH,0),(WIDTH,0,WIDTH,HEIGHT),
            (WIDTH,HEIGHT,0,HEIGHT),(0,HEIGHT,0,0)]
    return ALL_WALL_SEGMENTS

def draw_walls(surface):
    # Draw thick steel-blue walls with a darker outline
    for(x1,y1,x2,y2) in INTERNAL_WALLS:
        pygame.draw.line(surface, WALL_BORDER, (x1,y1),(x2,y2), 10)
        pygame.draw.line(surface, WALL_COLOR,  (x1,y1),(x2,y2),  6)
    pygame.draw.rect(surface, WALL_BORDER, (0,0,WIDTH,HEIGHT), 8)
    pygame.draw.rect(surface, WALL_COLOR,  (0,0,WIDTH,HEIGHT), 5)

def update_pose_velocity_model(x,y,theta,v,omega,dt):
    if abs(omega)<1e-6:
        return x+v*math.cos(theta)*dt, y+v*math.sin(theta)*dt, theta
    r=v/omega; xi=x-r*math.sin(theta); yi=y+r*math.cos(theta); dth=omega*dt
    return (xi+(x-xi)*math.cos(dth)-(y-yi)*math.sin(dth),
            yi+(x-xi)*math.sin(dth)+(y-yi)*math.cos(dth),
            (theta+dth)%(2*math.pi))

def line_seg_intersect(ax,ay,bx,by,cx,cy,dx,dy):
    dn=(ax-bx)*(cy-dy)-(ay-by)*(cx-dx)
    if abs(dn)<1e-10: return None
    t=((ax-cx)*(cy-dy)-(ay-cy)*(cx-dx))/dn
    u=-((ax-bx)*(ay-cy)-(ay-by)*(ax-cx))/dn
    if 0<=t<=1 and 0<=u<=1: return ax+t*(bx-ax), ay+t*(by-ay)
    return None

def get_sensor_readings(cx,cy,theta):
    ws=get_wall_segments(); dists=[]; pts=[]
    for i in range(NUM_SENSORS):
        a=theta+i*SENSOR_ANGLE_STEP
        sx=cx+math.cos(a)*CIRCLE_RADIUS; sy=cy+math.sin(a)*CIRCLE_RADIUS
        ex=cx+math.cos(a)*MAX_SENSOR_DISTANCE; ey=cy+math.sin(a)*MAX_SENSOR_DISTANCE
        cd=MAX_SENSOR_DISTANCE-CIRCLE_RADIUS; cp=(ex,ey)
        for(wx1,wy1,wx2,wy2) in ws:
            p=line_seg_intersect(sx,sy,ex,ey,wx1,wy1,wx2,wy2)
            if p:
                d=math.hypot(p[0]-sx,p[1]-sy)
                if d<cd: cd=d; cp=p
        dists.append(cd); pts.append(cp)
    return dists,pts

def pt_seg_dist_normal(px,py,ax,ay,bx,by):
    dx,dy=bx-ax,by-ay; lsq=dx*dx+dy*dy
    if lsq<1e-10:
        d=math.hypot(px-ax,py-ay)
        return (d,0,0) if d<1e-10 else (d,(px-ax)/d,(py-ay)/d)
    t=max(0,min(1,((px-ax)*dx+(py-ay)*dy)/lsq))
    cx=ax+t*dx; cy=ay+t*dy; dfx=px-cx; dfy=py-cy; d=math.hypot(dfx,dfy)
    return (0,0,0) if d<1e-10 else (d,dfx/d,dfy/d)

def collides(cx,cy):
    return any(pt_seg_dist_normal(cx,cy,*s)[0]<CIRCLE_RADIUS for s in get_wall_segments())

def resolve_collisions(x,y,dx,dy,substeps=12):
    sdx,sdy=dx/substeps,dy/substeps; nx,ny=x,y
    for _ in range(substeps):
        tx,ty=nx+sdx,ny+sdy
        if not collides(tx,ty): nx,ny=tx,ty; continue
        bd,bnx,bny=float('inf'),0,0
        for s in get_wall_segments():
            d,nnx,nny=pt_seg_dist_normal(nx,ny,*s)
            if d<bd: bd,bnx,bny=d,nnx,nny
        dot=sdx*bnx+sdy*bny
        tx,ty=nx+sdx-dot*bnx, ny+sdy-dot*bny
        if not collides(tx,ty): nx,ny=tx,ty
    return max(CIRCLE_RADIUS+2,min(WIDTH-CIRCLE_RADIUS-2,nx)), \
           max(CIRCLE_RADIUS+2,min(HEIGHT-CIRCLE_RADIUS-2,ny))

def draw_robot(s,cx,cy,th):
    pygame.draw.circle(s,RED,(int(cx),int(cy)),CIRCLE_RADIUS)
    pygame.draw.circle(s,WHITE,(int(cx),int(cy)),CIRCLE_RADIUS,2)
    pygame.draw.line(s,WHITE,(int(cx),int(cy)),
                     (int(cx+math.cos(th)*CIRCLE_RADIUS),
                      int(cy+math.sin(th)*CIRCLE_RADIUS)),3)

def draw_sensors(s,cx,cy,th,dists,pts):
    for i,(d,pt) in enumerate(zip(dists,pts)):
        a=th+i*SENSOR_ANGLE_STEP
        sx=cx+math.cos(a)*CIRCLE_RADIUS; sy=cy+math.sin(a)*CIRCLE_RADIUS
        hit=d<MAX_SENSOR_DISTANCE-CIRCLE_RADIUS-1
        color=(255,80,80) if hit else (100,180,255)
        width=2 if hit else 1
        pygame.draw.line(s,color,(int(sx),int(sy)),(int(pt[0]),int(pt[1])),width)
        if hit:
            pygame.draw.circle(s,(255,220,0),(int(pt[0]),int(pt[1])),4)

def draw_landmarks(s,cx,cy,obs):
    for i,(lx,ly) in enumerate(LANDMARKS):
        vis=any(o[0]==i for o in obs)
        # Outer glow ring
        pygame.draw.circle(s, (255,255,255) if vis else (100,100,100),
                           (lx,ly), LANDMARK_RADIUS+3, 2)
        # Filled circle
        pygame.draw.circle(s, GREEN if vis else (160,160,60), (lx,ly), LANDMARK_RADIUS)
        # Black border
        pygame.draw.circle(s, BLACK, (lx,ly), LANDMARK_RADIUS, 2)
        # Index label
        lbl=font_small.render(str(i+1),True,BLACK)
        s.blit(lbl,(lx-4,ly-5))
        # Observation line
        if vis:
            pygame.draw.line(s,(50,200,80,120),(int(cx),int(cy)),(lx,ly),1)

def draw_kf(s,mu,sigma):
    pygame.draw.circle(s,BLUE,(int(mu[0]),int(mu[1])),10,2)
    sx=math.sqrt(abs(sigma[0,0]))*3; sy=math.sqrt(abs(sigma[1,1]))*3
    sx=max(1,min(sx,300)); sy=max(1,min(sy,300))
    pygame.draw.ellipse(s,BLUE,
                        pygame.Rect(int(mu[0]-sx),int(mu[1]-sy),int(2*sx),int(2*sy)),1)
    pygame.draw.line(s,BLUE,(int(mu[0]),int(mu[1])),
                     (int(mu[0]+math.cos(mu[2])*16),int(mu[1]+math.sin(mu[2])*16)),2)

def draw_dotted(s,traj,color):
    for i in range(0,len(traj)-1,2):
        pygame.draw.line(s,color,
                         (int(traj[i][0]),int(traj[i][1])),
                         (int(traj[i+1][0]),int(traj[i+1][1])),2)

def draw_hud(s,vl,vr,th,nobs,err):
    lines=[f"Left  motor : {vl:+.1f}",
           f"Right motor : {vr:+.1f}",
           f"Heading     : {th%360:.1f} deg",
           f"Landmarks   : {nobs}/{len(LANDMARKS)}",
           f"Loc. error  : {err:.1f} px",
           f"[R] Reset"]
    panel=pygame.Surface((230,len(lines)*22+10),pygame.SRCALPHA)
    panel.fill((0,0,0,160))
    s.blit(panel,(8,8))
    for i,l in enumerate(lines):
        s.blit(font_med.render(l,True,WHITE),(12,12+i*22))

def draw_sensor_panel(s,dists):
    row_h=16; pad=6; col_w=110; cols=2
    rows=math.ceil(NUM_SENSORS/cols)
    pw=cols*col_w+pad*2; ph=rows*row_h+pad*2+18
    panel=pygame.Surface((pw,ph),pygame.SRCALPHA)
    panel.fill((0,0,0,170))
    hdr=font_small.render("Sensors (px)",True,YELLOW)
    panel.blit(hdr,(pad,pad))
    for i,d in enumerate(dists):
        col=i//rows; row=i%rows
        hit=d<MAX_SENSOR_DISTANCE-CIRCLE_RADIUS-1
        color=(255,80,80) if hit else (180,220,255)
        lbl=font_small.render(f"S{i+1:02d}: ",True,color)
        val=font_uni.render(f"{d:5.1f}" if hit else "∞",True,color)
        panel.blit(lbl,(pad+col*col_w, pad+18+row*row_h))
        panel.blit(val,(pad+col*col_w+45, pad+18+row*row_h))
    s.blit(panel,(8,HEIGHT-ph-8))

WHEEL_BASE=2*CIRCLE_RADIUS
def wheel_speeds_to_v_omega(vl,vr): return (vr+vl)/2,(vr-vl)/WHEEL_BASE

def get_landmark_obs(cx,cy,theta):
    obs=[]
    for i,(lx,ly) in enumerate(LANDMARKS):
        d=math.hypot(lx-cx,ly-cy)
        if d<=LANDMARKS_RANGE:
            b=math.atan2(ly-cy,lx-cx)-theta
            obs.append((i,
                        d+random.gauss(0,SENSOR_NOISE_STD),
                        b+random.gauss(0,BEARING_NOISE_STD)))
    return obs

def ekf_predict(mu,sigma,v,omega,dt):
    """EKF predict step: propagate pose mean and covariance through motion model."""
    x,y,th=mu
    if abs(omega)<1e-6:
        # Straight-line motion (arc radius → ∞, use linear approximation)
        mu_b=np.array([x+v*math.cos(th)*dt, y+v*math.sin(th)*dt, th])
        # A is the Jacobian of the motion model w.r.t. state [x, y, θ]
        A=np.array([[1,0,-v*math.sin(th)*dt],[0,1,v*math.cos(th)*dt],[0,0,1]])
    else:
        # Circular arc motion: ICC (Instantaneous Centre of Curvature) formulation
        r=v/omega
        mu_b=np.array([x-r*math.sin(th)+r*math.sin(th+omega*dt),
                       y+r*math.cos(th)-r*math.cos(th+omega*dt),
                       (th+omega*dt)%(2*math.pi)])
        # Jacobian for arc case — partial derivatives of arc equations w.r.t. θ
        A=np.array([[1,0,-r*math.cos(th)+r*math.cos(th+omega*dt)],
                    [0,1,-r*math.sin(th)+r*math.sin(th+omega*dt)],[0,0,1]])
    # R: process noise covariance — x/y variance from wheel slip, tiny θ variance
    # (heading error is dominated by position noise, so 0.01 keeps it stable)
    R=np.diag([MOTION_NOISE_STD**2, MOTION_NOISE_STD**2, 0.01])
    # Propagate covariance: Σ = A Σ Aᵀ + R
    return mu_b, A@sigma@A.T+R

def ekf_update(mu,sigma,obs):
    """EKF update step: correct pose using range+bearing observations of landmarks."""
    for(lm_idx,zd,zb) in obs:
        lx,ly=LANDMARKS[lm_idx]; x,y,th=mu
        # Predicted range and bearing from current estimated pose to landmark
        ed=math.hypot(lx-x,ly-y)
        if ed<1e-6: continue   # skip if robot is exactly on the landmark
        eb=math.atan2(ly-y,lx-x)-th
        # C is the Jacobian of the observation model h(x) w.r.t. [x, y, θ]
        # Row 0: ∂range/∂state, Row 1: ∂bearing/∂state
        C=np.array([[-(lx-x)/ed,-(ly-y)/ed,0],
                    [(ly-y)/ed**2,-(lx-x)/ed**2,-1]])
        # Q: measurement noise covariance for [range, bearing]
        Q=np.diag([SENSOR_NOISE_STD**2,BEARING_NOISE_STD**2])
        # Kalman gain: how much to trust the observation vs the prediction
        K=sigma@C.T@np.linalg.inv(C@sigma@C.T+Q)
        inn=np.array([zd-ed,zb-eb])
        # Wrap bearing innovation to [-π, π] to prevent sign-flip discontinuities
        inn[1]=(inn[1]+math.pi)%(2*math.pi)-math.pi
        mu=mu+K@inn; sigma=(np.eye(3)-K@C)@sigma
    return mu,sigma

SPAWN_X,SPAWN_Y,SPAWN_TH=820.0,600.0,0.0

def main():
    clock=pygame.time.Clock()
    rx,ry,rth=SPAWN_X,SPAWN_Y,SPAWN_TH
    mu=np.array([rx,ry,rth]); sigma=np.eye(3)*100.0
    ta,te=[],[]

    while True:
        dt=min(clock.tick(60)/1000.0,0.05)
        for e in pygame.event.get():
            if e.type==pygame.QUIT or \
               (e.type==pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                pygame.quit(); sys.exit()
            if e.type==pygame.KEYDOWN and e.key==pygame.K_r:
                rx,ry,rth=SPAWN_X,SPAWN_Y,SPAWN_TH
                mu=np.array([rx,ry,rth]); sigma=np.eye(3)*100.0
                ta.clear(); te.clear()

        keys=pygame.key.get_pressed()
        vl=vr=0.0
        if keys[pygame.K_UP]:    vl+=LINEAR_SPEED; vr+=LINEAR_SPEED
        if keys[pygame.K_DOWN]:  vl-=LINEAR_SPEED; vr-=LINEAR_SPEED
        if keys[pygame.K_LEFT]:  vl+=LINEAR_SPEED*0.5; vr-=LINEAR_SPEED*0.5
        if keys[pygame.K_RIGHT]: vl-=LINEAR_SPEED*0.5; vr+=LINEAR_SPEED*0.5

        v,omega=wheel_speeds_to_v_omega(vl,vr)
        nx,ny,nth=update_pose_velocity_model(rx,ry,rth,v,omega,dt)
        rx,ry=resolve_collisions(rx,ry,nx-rx,ny-ry); rth=nth

        mu,sigma=ekf_predict(mu,sigma,v,omega,dt)
        obs=get_landmark_obs(rx,ry,rth)
        if obs: mu,sigma=ekf_update(mu,sigma,obs)

        err=math.hypot(rx-mu[0],ry-mu[1])
        ta.append((rx,ry)); te.append((mu[0],mu[1]))

        dists,pts=get_sensor_readings(rx,ry,rth)
        screen.fill(DARK_BG)
        draw_walls(screen)
        if len(ta)>1: pygame.draw.lines(screen,GRAY,False,ta,2)
        draw_dotted(screen,te,ORANGE)
        draw_landmarks(screen,rx,ry,obs)
        draw_sensors(screen,rx,ry,rth,dists,pts)
        draw_robot(screen,rx,ry,rth)
        draw_kf(screen,mu,sigma)
        draw_hud(screen,vl,vr,math.degrees(rth),len(obs),err)
        draw_sensor_panel(screen,dists)
        pygame.display.flip()

if __name__=="__main__": main()
import sys, os, json, math
sys.path.insert(0, os.path.expanduser('~/sru-path-aware/sru-pathaware-deploy'))
import numpy as np, onnxruntime as ort
import path_obs
from path_obs import PathObsBuilder, assemble_policy_obs, goal_vector

def projected_gravity(quat):
    w, x, y, z = quat
    qv = np.array([-x, -y, -z]); p = np.array([0.0, 0.0, -1.0])
    return p + 2.0*(w*np.cross(qv,p) + np.cross(qv, np.cross(qv,p)))
from load import load, SESS

d,_ = load()
def col(c):
    return np.array([float(x) if x not in ('',) else np.nan for x in d[c]], dtype=float)

t = np.array([float(x) for x in d['t']])
x,y,z = col('robot_x'), col('robot_y'), col('robot_z')
roll,pitch,yaw = np.radians(col('robot_roll_deg')), np.radians(col('robot_pitch_deg')), np.radians(col('robot_yaw_deg'))
vl = np.stack([col('odom_vx'),col('odom_vy'),col('odom_vz')],1)
va = np.stack([col('odom_wx'),col('odom_wy'),col('odom_wz')],1)
cmd_rec = np.stack([col('cmd_vx'),col('cmd_vy'),col('cmd_wz')],1)
gate = col('motion_enabled')
pidx = col('path_index')
state = d['nav_state']

def quat_from_rpy(r,p,yaw):
    cr,sr=math.cos(r/2),math.sin(r/2); cp,sp=math.cos(p/2),math.sin(p/2); cy,sy=math.cos(yaw/2),math.sin(yaw/2)
    return np.array([cy*cp*cr+sy*sp*sr, cy*cp*sr-sy*sp*cr, cy*sp*cr+sy*cp*sr, sy*sp*cr-cy*cp*sr])  # w,x,y,z

def rot(q,v):
    w,qx,qy,qz=q
    R=np.array([[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*w),2*(qx*qz+qy*w)],
                [2*(qx*qy+qz*w),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*w)],
                [2*(qx*qz-qy*w),2*(qy*qz+qx*w),1-2*(qx*qx+qy*qy)]])
    return R@v

pw = np.load('path_world.npy')
MODEL = os.path.expanduser('~/sru-path-aware/sru-pathaware-deploy/models')
vaes = ort.InferenceSession(os.path.join(MODEL,'vae_encoder.onnx'), providers=['CPUExecutionProvider'])
pol  = ort.InferenceSession(os.path.join(MODEL,'policy.onnx'), providers=['CPUExecutionProvider'])
vin = vaes.get_inputs()[0].name
oin = pol.get_inputs()
obs_name, h_name, c_name = oin[0].name, oin[1].name, oin[2].name
print('policy inputs', [i.name for i in oin], 'vae in', vin)

# depth frames
import csv
rows=list(csv.DictReader(open(SESS+'/depth_raw/index.csv')))
t0=float(d['epoch_sec'][0])
dt=[]; d64=[]
import cv2
for r in rows:
    a=np.fromfile(os.path.join(SESS,'depth_raw',r['file']),dtype=np.uint16).reshape(int(r['height']),int(r['width'])).astype(np.float32)/1000.0
    a[(a<0.15)|(a>10)]=0.0
    d64.append(cv2.resize(a,(64,40),interpolation=cv2.INTER_LINEAR)[None,None])
    dt.append(float(r['epoch_sec'])-t0)
dt=np.array(dt); d64=np.array(d64)
def depth_at(tt):
    i=np.searchsorted(dt,tt,side='right')-1
    if i<0: return 0
    return i

# build path at first path tick
first = int(np.argmax(pidx>=0))
print('first path tick', first, 't', t[first])
builder=PathObsBuilder(z_offset=0.0, horizon_m=2.0)
builder.set_path(pw, pose=(np.array([x[first],y[first],z[first]]), quat_from_rpy(roll[first],pitch[first],yaw[first])))
h=np.zeros((1,1,512),np.float32); c=np.zeros((1,1,512),np.float32)
last_action=np.zeros(3)
prev_cmd=np.zeros(3)
alpha=np.array([0.1,0.5,0.5])
goal_w = pw[-1].copy()
rec=[]; prev_gate=0; steps=0
for i in range(1,len(t)):
    g = gate[i]
    if np.isnan(x[i]) or np.isnan(g): continue
    if g>0.5 and prev_gate<=0.5:
        # A pressed -> realign
        builder.realign(np.array([x[i],y[i],z[i]]), quat_from_rpy(roll[i],pitch[i],yaw[i]))
        prev_cmd=np.zeros(3)
    prev_gate=g
    if g<0.5: continue
    if not builder.has_path: continue
    if str(state[i])!='running': continue
    q=quat_from_rpy(roll[i],pitch[i],yaw[i])
    pos=np.array([x[i],y[i],z[i]])
    # published twist is in world -> rotate to base
    qinv=np.array([q[0],-q[1],-q[2],-q[3]])
    lin_b=rot(qinv, vl[i]); ang_b=rot(qinv, va[i])
    step=builder.step(pos,q)
    gvec=goal_vector(goal_w,pos,q)
    di=depth_at(t[i])
    emb=vaes.run(None,{vin:d64[di]})[0].reshape(-1).astype(np.float64)
    proprio12=np.concatenate([lin_b,ang_b,projected_gravity(q),last_action])
    obs=assemble_policy_obs(proprio12,gvec,step.distance_to_path,step.target_path,step.target_path_local,emb)
    out=pol.run(None,{obs_name:obs[None].astype(np.float32),h_name:h,c_name:c})
    raw=np.asarray(out[0]).reshape(3); h=np.asarray(out[1],np.float32); c=np.asarray(out[2],np.float32)
    last_action=raw
    act=np.tanh(raw)*np.array([1.5,1.0,1.0])
    prev_cmd=alpha*prev_cmd+(1-alpha)*act
    rec.append((t[i],prev_cmd.copy(),cmd_rec[i].copy(),step.s_track,step.distance_to_path,di))
    steps+=1
rec=np.array([(a[0],*a[1],*a[2],a[3],a[4],a[5]) for a in rec])
np.save('replay.npy',rec)
print('steps',steps)
print('  t    rep_vx rep_vy rep_wz | rec_vx rec_vy rec_wz | s_track d_path dframe')
for r in rec[::10]:
    print('%5.1f %6.2f %6.2f %7.2f | %6.2f %6.2f %6.2f | %6.2f %6.2f %4d'%(r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9]))
err=np.abs(rec[:,1:4]-rec[:,4:7]).mean(0)
print('mean abs err replay-vs-recorded', err)

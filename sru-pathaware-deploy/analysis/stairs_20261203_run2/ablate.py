import sys, os, json, math, csv
sys.path.insert(0, os.path.expanduser('~/sru-path-aware/sru-pathaware-deploy'))
import numpy as np, onnxruntime as ort, cv2
from path_obs import PathObsBuilder, assemble_policy_obs, goal_vector
from load import load, SESS

def projected_gravity(quat):
    w,x,y,z=quat; qv=np.array([-x,-y,-z]); p=np.array([0,0,-1.])
    return p+2.0*(w*np.cross(qv,p)+np.cross(qv,np.cross(qv,p)))

d,_=load()
def col(c): return np.array([float(x) if x not in ('',) else np.nan for x in d[c]],dtype=float)
t=np.array([float(x) for x in d['t']])
x,y,z=col('robot_x'),col('robot_y'),col('robot_z')
roll,pitch,yaw=np.radians(col('robot_roll_deg')),np.radians(col('robot_pitch_deg')),np.radians(col('robot_yaw_deg'))
vl=np.stack([col('odom_vx'),col('odom_vy'),col('odom_vz')],1); va=np.stack([col('odom_wx'),col('odom_wy'),col('odom_wz')],1)
gate=col('motion_enabled'); pidx=col('path_index'); state=d['nav_state']
def quat(r,p,yw):
    cr,sr=math.cos(r/2),math.sin(r/2);cp,sp=math.cos(p/2),math.sin(p/2);cy,sy=math.cos(yw/2),math.sin(yw/2)
    return np.array([cy*cp*cr+sy*sp*sr,cy*cp*sr-sy*sp*cr,cy*sp*cr+sy*cp*sr,sy*sp*cr-cy*cp*sr])
def rot(q,v):
    w,qx,qy,qz=q
    R=np.array([[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*w),2*(qx*qz+qy*w)],[2*(qx*qy+qz*w),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*w)],[2*(qx*qz-qy*w),2*(qy*qz+qx*w),1-2*(qx*qx+qy*qy)]])
    return R@v
pw=np.load('path_world.npy')
M=os.path.expanduser('~/sru-path-aware/sru-pathaware-deploy/models')
vaes=ort.InferenceSession(M+'/vae_encoder.onnx',providers=['CPUExecutionProvider'])
pol=ort.InferenceSession(M+'/policy.onnx',providers=['CPUExecutionProvider'])
vin=vaes.get_inputs()[0].name; oi=pol.get_inputs(); on,h_n,c_n=oi[0].name,oi[1].name,oi[2].name
rows=list(csv.DictReader(open(SESS+'/depth_raw/index.csv'))); t0=float(d['epoch_sec'][0])
dt=[];D=[]
for r in rows:
    a=np.fromfile(os.path.join(SESS,'depth_raw',r['file']),dtype=np.uint16).reshape(int(r['height']),int(r['width'])).astype(np.float32)/1000.0
    a[(a<0.15)|(a>10)]=0.0
    D.append(cv2.resize(a,(64,40),interpolation=cv2.INTER_LINEAR)[None,None]); dt.append(float(r['epoch_sec'])-t0)
dt=np.array(dt); D=np.array(D)
def depth_at(tt):
    i=np.searchsorted(dt,tt,side='right')-1
    return max(i,0)

def run(mode):
    b=PathObsBuilder(z_offset=0.0,horizon_m=2.0); first=28
    b.set_path(pw,pose=(np.array([x[first],y[first],z[first]]),quat(roll[first],pitch[first],yaw[first])))
    h=np.zeros((1,1,512),np.float32);c=np.zeros((1,1,512),np.float32);la=np.zeros(3);pc=np.zeros(3)
    alpha=np.array([0.1,0.5,0.5]); goal=pw[-1].copy(); pg=0; out=[]
    for i in range(1,len(t)):
        g=gate[i]
        if np.isnan(x[i]) or np.isnan(g): continue
        if g>0.5 and pg<=0.5:
            b.realign(np.array([x[i],y[i],z[i]]),quat(roll[i],pitch[i],yaw[i])); pc=np.zeros(3)
        pg=g
        if g<0.5 or not b.has_path or str(state[i])!='running': continue
        q=quat(roll[i],pitch[i],yaw[i]); pos=np.array([x[i],y[i],z[i]])
        qi=np.array([q[0],-q[1],-q[2],-q[3]]); lin=rot(qi,vl[i]); ang=rot(qi,va[i])
        st=b.step(pos,q); gv=goal_vector(goal,pos,q); di=depth_at(t[i])
        dep=D[di].copy()
        if mode=='zero': dep[:]=0
        elif mode=='freeze52':
            di52=depth_at(52.0); dep=D[di52].copy() if t[i]>52 else dep
        elif mode=='zero_after52' and t[i]>52: dep[:]=0
        emb=vaes.run(None,{vin:dep})[0].reshape(-1).astype(np.float64)
        p12=np.concatenate([lin,ang,projected_gravity(q),la])
        obs=assemble_policy_obs(p12,gv,st.distance_to_path,st.target_path,st.target_path_local,emb)
        o=pol.run(None,{on:obs[None].astype(np.float32),h_n:h,c_n:c})
        raw=np.asarray(o[0]).reshape(3); h=np.asarray(o[1],np.float32); c=np.asarray(o[2],np.float32); la=raw
        pc=alpha*pc+(1-alpha)*(np.tanh(raw)*np.array([1.5,1.,1.]))
        out.append((t[i],*pc))
    return np.array(out)

base=run('base') if False else None
import pickle
res={}
for m in ['base','zero','freeze52','zero_after52']:
    res[m]=run(m); print(m,'done')
pickle.dump(res,open('ablate.pkl','wb'))
for tt in [48,50,52,53,54,55,56,57,58,60,62,65,70]:
    line='%5.1f'%tt
    for m,r in res.items():
        i=np.argmin(np.abs(r[:,0]-tt)); line+=' | %s vx=%+5.2f wz=%+5.2f'%(m,r[i,1],r[i,3])
    print(line)

import sys, os, math
sys.path.insert(0, os.path.expanduser('~/sru-path-aware/sru-pathaware-deploy'))
import numpy as np
import path_obs
from path_obs import PathObsBuilder
from load import load, SESS
d,_=load()
def col(c): return np.array([float(x) if x not in ('',) else np.nan for x in d[c]],dtype=float)
t=np.array([float(x) for x in d['t']])
x,y,z=col('robot_x'),col('robot_y'),col('robot_z')
roll,pitch,yaw=np.radians(col('robot_roll_deg')),np.radians(col('robot_pitch_deg')),np.radians(col('robot_yaw_deg'))
def quat(r,p,yw):
    cr,sr=math.cos(r/2),math.sin(r/2);cp,sp=math.cos(p/2),math.sin(p/2);cy,sy=math.cos(yw/2),math.sin(yw/2)
    return np.array([cy*cp*cr+sy*sp*sr,cy*cp*sr-sy*sp*cr,cy*sp*cr+sy*cp*sr,sy*sp*cr-cy*cp*sr])
pw=np.load('path_world.npy')
b=PathObsBuilder(z_offset=0.0,horizon_m=2.0)
first=28
b.set_path(pw,pose=(np.array([x[first],y[first],z[first]]),quat(roll[first],pitch[first],yaw[first])))
for i in range(first,len(t)):
    if np.isnan(x[i]): continue
    q=quat(roll[i],pitch[i],yaw[i]); pos=np.array([x[i],y[i],z[i]])
    st=b.step(pos,q)
    if 53.9<t[i]<57.1 or abs(t[i]-60.0)<0.15 or abs(t[i]-65)<0.15 or abs(t[i]-70)<0.15:
        coarse_b,_=b.geometry.to_base(pos,q)
        L=st.target_path_local.reshape(5,4)
        print('t=%5.1f s_track=%.2f d_path=%.3f'%(t[i],st.s_track,st.distance_to_path))
        print('   local dir(x,y,z)       logd')
        for j in range(5):
            print('   %6.3f %6.3f %6.3f   %5.3f'%tuple(L[j]))
        # nearest coarse point ahead
        print('   coarse[13:15] base:'); print(np.round(coarse_b[13:15],2))

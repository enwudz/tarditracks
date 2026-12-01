import numpy as np, pandas as pd, warnings
import legwave as lw
warnings.simplefilter("ignore")
P={"biped":lw.BodyPlan.biped(),"quadruped":lw.BodyPlan.quadruped(),"6-legged":lw.BodyPlan.pairs(3),
   "tardigrade":lw.BodyPlan.tardigrade(),"8-legged":lw.BodyPlan.pairs(4),"centipede":lw.BodyPlan.pairs(21,name="centipede")}
cases=[("biped","walk",np.nan,.5),("biped","hop",np.nan,0),
 ("quadruped","LS walk",.25,.5),("quadruped","DS walk",.75,.5),("quadruped","trot",.5,.5),("quadruped","pace",0,.5),("quadruped","bound",.5,0),
 ("6-legged","tripod",.5,.5),("6-legged","tetrapod",1/3,1/3),("6-legged","wave",1/6,.5),
 ("tardigrade","tetrapod",1/3,2/3),("8-legged","alt tetrapod",.5,.5),("centipede","7-seg wave",1/7,.5),("centipede","direct wave",1-1/7,0)]
rows=[]
for pl,g,a,c in cases:
    st=lw.simulate(P[pl],a,c,duty=.6,phase_sd=.02,seed=1)
    r=lw.analyse(st,P[pl])
    rows.append(dict(plan=pl,gait=g,a_true=a,c_true=c,a=lw.circ_mean(r.ipsi_lag),c=lw.circ_mean(r.contra_offset),R=r.wave_R.median(),n=len(r),dir=r.wave_dir.mode()[0]))
print(pd.DataFrame(rows).round(3).to_string())
# rotary vs transverse gallop: single wave can't express -> per-segment offsets
q=P["quadruped"]
for name,ph in {"transverse":{"LH":0,"RH":.1,"LF":.4,"RF":.5},"rotary":{"LH":0,"RH":.1,"RF":.4,"LF":.5}}.items():
    r=lw.analyse(lw.simulate(q,0,0,per_leg=ph,phase_sd=.01,duty=.3),q)
    print(name, {k:round(lw.circ_mean(r[k]),3) for k in ["ipsi_lag","contra_offset","contra_LH_RH","contra_LF_RF"]}, "R",round(r.wave_R.median(),3))
# disruption detection
h=P["6-legged"]
base=lw.simulate(h,.5,.5,phase_sd=.02,clip="ok")
dis=lw.simulate(h,.5,.5,phase_sd=.02,p_extra=.1,clip="extra")
dri=lw.simulate(h,.5,.5,phase_sd=.02,freq_mismatch={"L1":.15},clip="drift")
print(lw.disruption_metrics(pd.concat([base,dis,dri]),h).round(3).to_string())

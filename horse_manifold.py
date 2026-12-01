import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
rng=np.random.default_rng(1)
LEGS=['LH','LF','RH','RF']; SEG={'LH':0,'RH':0,'LF':1,'RF':1}; SIDE={'LH':0,'LF':0,'RH':1,'RF':1}
# idealised footfall (touchdown) phases relative to LH, duty factor, relative stride length, stride frequency (Hz)
G={'walk':  dict(ph={'LH':0,'LF':.25,'RH':.5,'RF':.75},duty=.65,A=1.0,f=0.9,c='#1D9E75'),
   'tölt':  dict(ph={'LH':0,'LF':.25,'RH':.5,'RF':.75},duty=.45,A=1.2,f=1.5,c='#7F77DD'),
   'trot':  dict(ph={'LH':0,'RF':0,'RH':.5,'LF':.5},duty=.42,A=1.4,f=1.4,c='#378ADD'),
   'pace':  dict(ph={'LH':0,'LF':0,'RH':.5,'RF':.5},duty=.40,A=1.5,f=1.6,c='#D4537E'),
   'gallop':dict(ph={'LH':0,'RH':.1,'LF':.4,'RF':.5},duty=.28,A=2.4,f=2.0,c='#D85A30')}
def wave(ph):   # a = fore after hind (same side), c = right after left (hind), circular means over sides/segments
    a=np.angle(np.mean([np.exp(2j*np.pi*(ph[s+'F']-ph[s+'H'])) for s in 'LR']))/2/np.pi%1
    c=np.angle(np.mean([np.exp(2j*np.pi*(ph['R'+x]-ph['L'+x])) for x in 'HF']))/2/np.pi%1
    return a,c
# ---------- simulate frames
rows=[]
for g,p in G.items():
    for stride in range(60):
        ph={l:p['ph'][l]+rng.normal(0,.02) for l in LEGS}; duty=p['duty']+rng.normal(0,.02); A=p['A']*(1+rng.normal(0,.05))
        for t in np.linspace(0,1,40,endpoint=False):
            pos={}
            for l in LEGS:
                u=(t-ph[l])%1     # time since touchdown, in cycles
                pos[l]= A*(0.5-u/duty) if u<duty else A*(-0.5+(u-duty)/(1-duty))
            rows.append(dict(gait=g,t=t,**{'pos_'+l:pos[l] for l in LEGS},down=sum((t-ph[l])%1<duty for l in LEGS)))
F=pd.DataFrame(rows)
X=F[['pos_'+l for l in LEGS]].values
pca=PCA(3).fit(X); Z=pca.transform(X); print('PCA var',pca.explained_variance_ratio_.round(3))
# ---------- figure
fig=plt.figure(figsize=(18,10))
# A. footfall (gait) diagrams
ax=fig.add_subplot(2,3,1)
y=0; ticks=[]
for g,p in G.items():
    for i,l in enumerate(['LF','RF','LH','RH']):
        s=p['ph'][l]; d=p['duty']
        for k in (-1,0,1):
            x0=s+k; ax.barh(y-i*0.18, d, left=x0, height=0.14, color=p['c'])
        ticks.append((y-i*0.18,f'{g} {l}' if i==0 else l))
    y-=1
ax.set_xlim(0,1); ax.set_yticks([t for t,_ in ticks]); ax.set_yticklabels([n for _,n in ticks],fontsize=7)
ax.set_xlabel('step cycle (bars = hoof on the ground)'); ax.set_title('A. Idealised footfall patterns')
# B. Hildebrand plot
ax=fig.add_subplot(2,3,2)
for g,p in G.items():
    a,_=wave(p['ph']); ax.scatter(a*100,p['duty']*100,s=120,color=p['c'],zorder=3); ax.annotate(g,(a*100,p['duty']*100),xytext=(6,6),textcoords='offset points')
ax.set_xlim(0,100); ax.set_ylim(0,100); ax.set_xlabel('fore footfall after same-side hind (% of cycle)'); ax.set_ylabel('duty factor (%)')
ax.set_title('B. Hildebrand-style plot (symmetrical gaits use this)')
# C. wave coordinates with tardigrade density
ax=fig.add_subplot(2,3,3)
try:
    f=pd.read_pickle('fits.pkl'); H,_,_=np.histogram2d(f.ipsi_lag,f.contra_offset,bins=25,range=[[0,1],[0,1]])
    ax.imshow(H.T,origin='lower',extent=[0,1,0,1],cmap='Greys',aspect='auto',alpha=.8)
except Exception: pass
for g,p in G.items():
    a,c=wave(p['ph']); ax.scatter(a,c,s=140,color=p['c'],edgecolor='k',zorder=3); ax.annotate(g+(' / tölt' if g=='walk' else ''),(a,c),xytext=(-8,10),textcoords='offset points',ha='right') if g!='tölt' else None
ax.set_xlabel('ipsilateral lag: fore after hind, same side (cycles / segment)'); ax.set_ylabel('contralateral offset: right after left (cycles)')
ax.set_title('C. Same wave coordinates as the tardigrades\n(grey = H. exemplaris strides)')
# D-F. frame-by-frame manifold
for k,(i,j,title) in enumerate([(0,1,'D. Limb-position manifold, PC1–PC2'),(0,2,'E. PC1–PC3')]):
    ax=fig.add_subplot(2,3,4+k)
    for g,p in G.items():
        m=F.gait==g; ax.scatter(Z[m,i],Z[m,j],s=2,color=p['c'],label=g)
    ax.set_xlabel(f'PC{i+1}'); ax.set_ylabel(f'PC{j+1}'); ax.set_title(title); ax.set_aspect('equal')
    if k==0: ax.legend(markerscale=6,fontsize=9)
ax=fig.add_subplot(2,3,6,projection='3d')
for g,p in G.items():
    m=(F.gait==g).values; ax.scatter(Z[m,0],Z[m,1],Z[m,2],s=1,color=p['c'])
ax.set_title('F. PC1–PC3 in 3D: one ring per gait'); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
plt.tight_layout(); plt.savefig('horse_gait_manifold.png',dpi=110)
for g,p in G.items(): print(g, [round(v,2) for v in wave(p['ph'])], 'duty',p['duty'])

"""Double-coated inclusion of Fig. 1: elliptical core, gamma_2 = 2.6, N = 16."""
import json, numpy as np, design_double as M
p=M.CORES['ellipse']; c0,s0=p['c0'],p['sigma0']; N=8
x=M.concentric_start(s0,0.5*(1+2.4),2.4,p['sigma1_init'],N)
for t in np.linspace(1/p['n_shape'],1,p['n_shape']):
    x,res=M.solve(x,[t*c for c in c0],s0,2.4,N)
for g2 in (2.5,2.6):
    x,res=M.solve(x,c0,s0,g2,N); print(g2,res,flush=True)
x,res=M.solve(x,c0,s0,2.6,N,n_pts=512,max_iter=12)
for Nn in (12,16):
    k=(len(x)-3)//2
    x=np.r_[x[:3],x[3:3+k],np.zeros(Nn-k),x[3+k:],np.zeros(Nn-k)]
    x,res=M.solve(x,c0,s0,2.6,Nn,n_pts=384,max_iter=80); print(Nn,res,flush=True)
x,res=M.solve(x,c0,s0,2.6,16,n_pts=512,max_iter=15)
r=M.evaluate(x,c0,s0,2.6,16); r['x']=list(map(float,x))
print({k:r[k] for k in ('gamma1','sigma1','sigma2','eps_N','eps_ext','d_min','geometry_ok')})
json.dump(dict(core='ellipse',N=16,c0=c0,sigma0=s0,designs={'2.60':r}),open('designs/designs_ellipse_N16_g26.json','w'),indent=1)

"""Theorem 4.3: Newton solution of F(delta, y) = 0 for the car-shaped core scaled by delta, for N = 1, 2, 3, 6."""
import numpy as np
car=np.array([0.41-0.08j,0.05-0.1j,0.01j,-0.01+0.07j,-0.02,-0.02j,-0.01j,0.01])
g1,g2,s0,s1=1.0,1.4,3.0,0.2
r=(g1/g2)**2
s2s=max(np.roots([1-r,(s1-1)*(1+r),-s1*(1-r)]).real)
lam=lambda a,b:(a+b)/(2*(a-b))
n=192; th=2*np.pi*np.arange(n)/n; e=np.exp(1j*th); h=2*np.pi/n
def curve(g,a0,a):
    z=g*e+a0; dz=1j*g*e; ddz=-g*e
    for k,ak in enumerate(a,1):
        ek=np.exp(-1j*k*th)*ak*g**(-k); z=z+ek; dz=dz-1j*k*ek; ddz=ddz-k*k*ek
    return z,dz,ddz
def F(delta,y,N,nmax=None):
    nmax=nmax or N
    s2=y[0]; a1=y[1:1+N]+1j*y[1+N:1+2*N]; b=y[1+2*N:]; M=N-1; a2=b[:M]+1j*b[M:]
    c=curve(1.0,0,car); core=tuple(delta*v for v in c)
    geo=[core,curve(g1,0,a1),curve(g2,a2[0] if M else 0,a2[1:] if M else [])]
    sig=[s0,s1,s2,1.0]
    Z=np.concatenate([q[0] for q in geo]); dZ=np.concatenate([q[1] for q in geo]); sp=np.abs(dZ); NU=-1j*dZ/sp; W=sp*h
    D=Z[:,None]-Z[None,:]
    with np.errstate(all='ignore'): K=np.real(D*np.conj(NU)[:,None])/np.abs(D)**2*W[None,:]/(2*np.pi)
    L=np.empty(3*n)
    for i,(z,dz,ddz) in enumerate(geo):
        s=slice(i*n,(i+1)*n); spi=np.abs(dz); kap=np.imag(np.conj(dz)*ddz)/spi**3
        K[s,s][np.diag_indices(n)]=kap*spi*h/(4*np.pi); L[s]=lam(sig[i],sig[i+1])
    phi=np.linalg.solve(np.diag(L)-K,np.column_stack([NU.real,NU.imag]))
    ns=np.arange(1,nmax+1)
    I=np.array([(Z**k*W)@phi for k in ns])
    return -(I[:,0]+1j*I[:,1])/(4*np.pi*ns), -(I[:,0]-1j*I[:,1])/(4*np.pi*ns), geo
def G(delta,y,N):
    e1,e2,_=F(delta,y,N); return np.r_[e2[0].real,e1.real,e1.imag,e2[1:].real,e2[1:].imag], e2[0].imag
for N in (1,2,3,6):
    y=np.zeros(4*N-1); y[0]=s2s
    for delta in (0.02,0.05,0.1,0.2,0.3,0.4):
        for it in range(12):
            f,im=G(delta,y,N)
            if np.abs(f).max()<1e-13: break
            J=np.empty((4*N-1,4*N-1))
            for l in range(4*N-1):
                yy=y.copy(); yy[l]+=1e-6; J[:,l]=(G(delta,yy,N)[0]-f)/1e-6
            y=y-np.linalg.solve(J,f)
        f,im=G(delta,y,N); e1,e2,geo=F(delta,y,N,N+3)
        print(f"N={N} delta={delta}: res {np.abs(f).max():.1e} Im e2_1 {abs(im):.1e} cond J {np.linalg.cond(J):.1e} sigma2 {y[0]:.6f} (star {s2s:.6f}) max|a| {np.abs(y[1:]).max() if N>0 else 0:.2e}  next entries {max(np.abs(e1[N:]).max(),np.abs(e2[N:]).max()):.1e}")

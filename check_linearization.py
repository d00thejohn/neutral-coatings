"""Lemma C.2: the linearization (C.6)-(C.8) at the neutral coated disk against finite differences of the BIE."""
import numpy as np, fpt_tools as T
g1, g2, s1 = 1.0, 1.5, 0.2
r = (g1/g2)**2
s2 = max(np.roots([1-r, (s1-1)*(1+r), -s1*(1-r)]).real)
lam = lambda a,b: (a+b)/(2*(a-b))
l1, l2 = lam(s1,s2), lam(s2,1.0)
print("neutral check 2l1 g2^2+2l2 g1^2 =", 2*l1*g2**2+2*l2*g1**2)
N=5; n=512
def curve(g, a0, a):          # Psi(w)=w+a0+sum a_k w^-k on |w|=g
    th=2*np.pi*np.arange(n)/n; e=np.exp(1j*th)
    z=g*e+a0; dz=1j*g*e; ddz=-g*e
    for k,ak in enumerate(a,1):
        ek=np.exp(-1j*k*th); z=z+ak*g**(-k)*ek; dz=dz-1j*k*ak*g**(-k)*ek; ddz=ddz-k*k*ak*g**(-k)*ek
    return z,dz,ddz
def e_coeffs(a1, a20, a2, sig2, nmax=N):
    geo=[curve(g1,0,a1), curve(g2,a20,a2)]; sig=[s1,sig2,1.0]; h=2*np.pi/n
    Z=np.concatenate([q[0] for q in geo]); dZ=np.concatenate([q[1] for q in geo])
    sp=np.abs(dZ); NU=-1j*dZ/sp; W=sp*h
    D=Z[:,None]-Z[None,:]
    with np.errstate(all='ignore'): K=np.real(D*np.conj(NU)[:,None])/np.abs(D)**2*W[None,:]/(2*np.pi)
    lamv=np.empty(2*n)
    for i,(z,dz,ddz) in enumerate(geo):
        s=slice(i*n,(i+1)*n); spi=np.abs(dz); kap=np.imag(np.conj(dz)*ddz)/spi**3
        K[s,s][np.diag_indices(n)]=kap*spi*h/(4*np.pi); lamv[s]=lam(sig[i],sig[i+1])
    phi=np.linalg.solve(np.diag(lamv)-K, np.column_stack([NU.real,NU.imag]))
    ns=np.arange(1,nmax+1)
    I1=np.array([np.sum(Z**k*W*phi[:,0]) for k in ns]); I2=np.array([np.sum(Z**k*W*phi[:,1]) for k in ns])
    return -(I1+1j*I2)/(4*np.pi*ns), -(I1-1j*I2)/(4*np.pi*ns)
e1b,e2b=e_coeffs(np.zeros(N),0,np.zeros(N),s2)
print("base e1",np.abs(e1b).max()," base e2",np.abs(e2b).max())
d=lambda m: 4*l1*l2+(g1/g2)**(2*m)
h=1e-6
def deriv(**kw):
    a1=np.zeros(N,complex); a2=np.zeros(N,complex); a20=0j; sg=s2
    if 'a1' in kw: k,v=kw['a1']; a1[k-1]=h*v
    if 'a2' in kw: k,v=kw['a2']
    if 'a2' in kw:
        if k==0: a20=h*v
        else: a2[k-1]=h*v
    if 'sig' in kw: sg=s2+h
    e1,e2=e_coeffs(a1,a20,a2,sg); return (e1-e1b)/h,(e2-e2b)/h
for k in (1,2,3):
  for v in (1,1j):
    de1,de2=deriv(a1=(k,v))
    pred1=np.zeros(N,complex); pred2=np.zeros(N,complex)
    pred1[k-1]=(g2/g1)**2*v/d(k)
    if k+2<=N: pred2[k+1]=2*l1*g2**2*v/d(k+2)
    print(f"a1,{k} dir {v}: |de1-pred|={np.abs(de1-pred1).max():.2e} |de2-pred|={np.abs(de2-pred2).max():.2e}  de1={np.round(de1,4)} de2={np.round(de2,4)}")
for k in (0,1,2):
  for v in (1,1j):
    de1,de2=deriv(a2=(k,v))
    pred1=np.zeros(N,complex); pred2=np.zeros(N,complex)
    if k>=1: pred1[k-1]=-(g1/g2)**(2*k)*v/d(k)
    if k+2<=N: pred2[k+1]=-2*l1*g2**2*v/d(k+2)
    print(f"a2,{k} dir {v}: |de1-pred|={np.abs(de1-pred1).max():.2e} |de2-pred|={np.abs(de2-pred2).max():.2e}  de1={np.round(de1,4)} de2={np.round(de2,4)}")
de1,de2=deriv(sig=1)
dl1=(lam(s1,s2+h)-l1)/h; dl2=(lam(s2+h,1)-l2)/h
print("sigma: de2_1 =",de2[0]," pred =",-(2*dl1*g2**2+2*dl2*g1**2)/d(1), " other |de|:",np.abs(de1).max(),np.abs(de2[1:]).max())

"""Sharp jet-stability example and finite-shot expectation-only discrimination.
Seeded, no quantum SDK. All observations are simulated, not hardware data.
"""
from pathlib import Path
import math, itertools, csv
import numpy as np
from numpy.linalg import norm, eigvalsh, eigh
from scipy.linalg import null_space
from math import factorial
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; FIG=ROOT/'figures'; OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
U=1.

def setup(ell, qubits=False):
    p=ell+1; d=2*p+1; D=2**int(np.ceil(np.log2(d))) if qubits else d
    k=np.arange(D,dtype=float)-p
    psi=np.zeros(D,complex); psi[:d]=1/np.sqrt(d)
    V=np.column_stack([(-1j*k)**j*psi/factorial(j) for j in range(ell+1)])
    Q,_=np.linalg.qr(V); PV=Q@Q.conj().T; PW=np.eye(D)-PV
    alpha=eigvalsh(V.conj().T@V)[0]
    return k,psi,V,PV,PW,alpha

def vector(ell,h,k,psi):
    # Laurent coefficients of prod(sin(t)-h*z_j), z_j upper roots of z^(2p)+1.
    p=ell+1; d=2*p+1; roots=np.exp(1j*np.pi*(2*np.arange(p)+1)/(2*p))
    # polynomial dictionary freq k in exp(-ikt): sin t = i/2 exp(-it) -i/2 exp(it)
    c={0:1.+0j}
    for z in roots:
        nxt={}
        for key,val in c.items():
            for n,w in [(0,-h*z),(1,0.5j),(-1,-0.5j)]: nxt[key+n]=nxt.get(key+n,0)+val*w
        c=nxt
    v=np.zeros(len(k),complex); v[:d]=np.sqrt(d)*np.conj([c.get(int(j),0) for j in k[:d]])
    return np.sqrt(U)*v/norm(v), np.sqrt(U)/norm(v)

def construction(ell,qubits=False):
    k,psi,V,PV,PW,alpha=setup(ell,qubits)
    v0,_=vector(ell,0.,k,psi); e=v0/norm(v0)
    # exact derivative of vector before normalisation: coeff of -sum roots sin(t)^ell
    p=ell+1; roots=np.exp(1j*np.pi*(2*np.arange(p)+1)/(2*p))
    raw=np.zeros(len(k),complex)
    c={0:1.+0j}
    for _ in range(ell):
        nxt={}
        for key,val in c.items():
            for n,w in [(1,0.5j),(-1,-0.5j)]: nxt[key+n]=nxt.get(key+n,0)+val*w
        c=nxt
    raw[:2*p+1]=np.sqrt(2*p+1)*np.conj([-roots.sum()*c.get(int(j),0) for j in k[:2*p+1]])
    _,c0=vector(ell,0,k,psi); w=PV@(c0*raw)
    f=w/norm(w)
    # ell=0: f is the ground probe; keep H psi=0 and use a non-ground reference for spectral sharpness
    # spectral construction is used only for ell>=1 (see proof).
    Ppsi=np.outer(psi,psi.conj()); Pee=np.outer(e,e.conj()); Pff=np.outer(f,f.conj())
    if ell>=1:
        H=2.0*(np.eye(len(k))-Ppsi-Pee-Pff)+1.25*(Pee+Pff)-(np.sqrt(5)/4)*(np.outer(e,f.conj())+np.outer(f,e.conj()))
    else:
        H=2.0*(np.eye(len(k))-Ppsi-Pee)+1.25*Pee
    H=(H+H.conj().T)/2
    return k,psi,V,PV,PW,alpha,H,e,f,v0

def bound(ell,k,V,alpha,eps):
    # Dimensionless unit t, centred full generator and corresponding amplitude frame.
    p=ell+1; kap=np.ptp(k)/2; kc=k-(k.max()+k.min())/2
    VV=np.column_stack([(-1j*kc)**j*V[:,0]/factorial(j) for j in range(p)])
    alpha=eigvalsh(VV.conj().T@VV)[0]
    nodes=np.linspace(-1,1,p) if p>1 else np.array([0.])
    A=np.vander(nodes,N=p,increasing=True); rows=np.sum(np.abs(np.linalg.inv(A)),axis=1)
    h=min(1.,(eps/U)**(1/(2*p))) if eps>0 else 0.
    if h==0:return 0.,0.
    c=(U/2)*(2*kap)**(2*p)/factorial(2*p)
    q=2*((ell+1)*eps+c*h**(2*p))
    rem=np.sqrt(U)*kap**p*h**p/factorial(p)
    bs=rows*h**(-np.arange(p))*(np.sqrt(q)+rem)
    # min of aggregate and trivial norm budget
    delta=min(U,float(np.sum(bs**2)/alpha)); eta=min(U,delta+np.sqrt(U*delta))
    return delta,eta

def write(name,rows):
    with open(OUT/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# Three-qubit simulator: known Pauli measurement models for both synthetic Hamiltonians.
P0=np.eye(2); PX=np.array([[0,1],[1,0]]); PY=np.array([[0,-1j],[1j,0]]); PZ=np.diag([1,-1]); Pdict={'I':P0,'X':PX,'Y':PY,'Z':PZ}
words=list(map(''.join,itertools.product('IXYZ',repeat=3)))
P=np.array([np.kron(np.kron(Pdict[w[0]],Pdict[w[1]]),Pdict[w[2]]) for w in words]); wt=np.array([sum(x!='I' for x in w) for w in words]);

def energy_model(H,states,noise):
    eps,p,r=noise; c=np.real(np.einsum('aij,ji->a',P,H))/8
    L=float(np.sum(np.abs(c[1:]))); UY=np.cos(eps/2)*np.eye(8)-1j*np.sin(eps/2)*P[words.index('YII')]
    s=UY@states
    ex=np.real(np.einsum('is,aij,js->as',s.conj(),P,s)); ex[1:]*=(1-p)*(1-2*r)**wt[1:,None]
    mean=c[1:]@ex[1:]; eta=2*abs(np.sin(eps/2))+2*p
    bias=L*eta+float(np.sum(np.abs(c[1:])*(1-(1-2*r)**wt[1:])))
    return c[0],L,mean,bias

def sample_model(model,N,rep,rng):
    c,L,mean,bias=model
    if L==0:return np.full((rep,len(mean)),c)
    b=rng.binomial(N,np.clip((mean/L+1)/2,0,1),size=(rep,len(mean)))
    return c+L*(2*b/N-1)

def rad(m1,m2,N,weights,fail):
    # independent samples for both energy measurements
    return np.sum(np.abs(weights),axis=1)*(m1[3]+m2[3])+np.sqrt(2*np.log(2*len(weights)/fail)*(m1[1]**2+m2[1]**2)/N*np.sum(weights**2,axis=1))

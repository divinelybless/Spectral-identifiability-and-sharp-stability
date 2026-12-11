"""Independent random nominal H and random subspace-rotation perturbations.
All tests use the same preparation budget; controls compare identical models.
Generator and accessible space as in the sharpness paper, padded to 3 qubits.
"""
from spectral_common import *
from scipy.optimize import minimize_scalar, brentq
import platform, json
rng=np.random.default_rng(202612113)
REPS=50
methods=['curve','jet','extra','contrast','critical','rayleigh']
def proj(v): return np.outer(v,v.conj())
def unit(v):
    n=norm(v)
    if n<1e-12: raise ValueError('zero projected vector')
    return v/n
def randvec(): return rng.normal(size=8)+1j*rng.normal(size=8)
def expectation(H,s): return float(np.real(np.vdot(s,H@s)))
def make_case(ell):
    k,psi,V,PV,PW,alpha=setup(ell,True)
    Q=null_space(psi.conj()[None,:]); G=rng.normal(size=(7,7))+1j*rng.normal(size=(7,7))
    A=np.eye(7)+G@G.conj().T/14
    H=Q@A@Q.conj().T
    inv=Q@np.linalg.inv(A)@Q.conj().T
    u0=1/eigvalsh(PW@inv@PW)[-1]
    e=unit(PW@randvec()); f=unit((PV-proj(psi))@randvec())
    return k,psi,PV,PW,Q,H,u0,e,f

def diagnostics(Ha,Hb,states,W,x,psi,plus,minus,budget,noise):
    m=states.shape[1]; N=budget//(2*m); Ne=budget//2; Nc=budget//4
    def compare(S,n,weights):
        a,b=energy_model(Ha,S,noise),energy_model(Hb,S,noise)
        y=sample_model(a,n,REPS,rng)-sample_model(b,n,REPS,rng)
        return np.any(np.abs(y@weights.T)>rad(a,b,n,weights,.05),axis=1)
    a,b=energy_model(Ha,states,noise),energy_model(Hb,states,noise)
    y=sample_model(a,N,REPS,rng)-sample_model(b,N,REPS,rng)
    curve=np.any(np.abs(y)>rad(a,b,N,np.eye(m),.05),axis=1)
    jet=np.any(np.abs(y@W.T)>rad(a,b,N,W,.05),axis=1)
    extra=compare(plus[:,None],Ne,np.ones((1,1)))
    contrast=compare(np.column_stack([plus,minus]),Nc,np.array([[1.,-1.]]))
    critical=compare(x[:,None],Ne,np.ones((1,1)))
    px=energy_model(Hb,psi[:,None],noise); bx=energy_model(Hb,x[:,None],noise)
    ry=(sample_model(px,Ne,REPS,rng)-sample_model(bx,Ne,REPS,rng))[:,0]
    witness=ry>rad(px,bx,Ne,np.ones((1,1)),.05)[0]
    return np.column_stack([curve,jet,extra,contrast,critical,witness])

cases=[]; trials=[]; slopes=[]
for ell in (1,2):
    for instance in range(6):
        k,psi,PV,PW,Q,H,u0,e0,f0=make_case(ell)
        p=ell+1; m=4*p+1; t=2*np.pi*np.arange(m)/m
        states=psi[:,None]*np.exp(-1j*k[:,None]*t)
        freqs=np.arange(-2*p,2*p+1)
        W=np.real(np.array([((-1j*freqs)**j/factorial(j))@np.exp(1j*freqs[:,None]*t)/m for j in range(2*ell+1)]))
        # At the exact threshold, check Proposition on an independently chosen rotation.
        Ac=H-u0*PW; _,vec=eigh(Q.conj().T@Ac@Q); xc=Q@vec[:,0]
        B=u0*(np.outer(e0,f0.conj())+np.outer(f0,e0.conj()))
        ae=norm(PW@xc); af=norm(PV@xc); ec=unit(PW@xc); fc=unit(PV@xc)
        contrast_B=2*np.real(np.vdot(ec,B@fc)); pred=max(0.,ae*af*contrast_B)
        assert abs(expectation(B,xc)-ae*af*contrast_B)<1e-10
        for zsmall in (1e-3,1e-4,1e-5):
            v=np.cos(zsmall)*e0+np.sin(zsmall)*f0
            Dz=u0*(PW-proj(e0)+proj(v))
            actual=-eigvalsh(H-Dz)[0]/zsmall
            slopes.append(dict(ell=ell,instance=instance,z=zsmall,predicted=pred,actual=actual,abs_error=abs(pred-actual)))
        for ratio in (.9,1.1):
            u=u0*ratio; D0=u*PW; Ha=H-D0
            vals,vec=eigh(Q.conj().T@Ha@Q); x=Q@vec[:,0]
            e=unit(PW@x); f=unit(PV@x); plus=(e+f)/np.sqrt(2); minus=(e-f)/np.sqrt(2)
            for z in (.15,.30):
                v=np.cos(z)*e0+np.sin(z)*f0; Dz=u*(PW-proj(e0)+proj(v)); Hb=H-Dz
                assert eigvalsh(Dz)[0]>=-1e-12 and eigvalsh(Dz)[-1]<=u+1e-12
                delta=Ha-Hb; sig=np.real(np.sum(states.conj()*(delta@states),axis=0))
                gain=expectation(Hb,psi)-expectation(Hb,x)
                cid=f'{ell}-{instance}-{ratio:.1f}-{z:.2f}'
                cases.append(dict(case=cid,ell=ell,instance=instance,ratio=ratio,z=z,u0=u0,u=u,nominal_gap=vals[0],ground_A=eigvalsh(Ha)[0],ground_B=eigvalsh(Hb)[0],curve_signal=max(abs(sig)),jet_signal=max(abs(W@sig)),extra_signal=expectation(delta,plus),contrast_signal=expectation(delta,plus)-expectation(delta,minus),critical_signal=expectation(delta,x),rayleigh_gain=gain))
                for budget in (10000,1000000):
                    for label,noise in [('ideal',(0.,0.,0.)),('mild',(.002,.001,.001))]:
                        for arm,alternative in [('alternative',Hb),('null',Ha)]:
                            result=diagnostics(Ha,alternative,states,W,x,psi,plus,minus,budget,noise)
                            witness_truth=expectation(alternative,psi)-expectation(alternative,x)
                            for j,row in enumerate(result):
                                trials.append(dict(case=cid,ell=ell,instance=instance,ratio=ratio,z=z,budget=budget,noise=label,arm=arm,trial=j,**{key:int(val) for key,val in zip(methods,row)},false_witness=int(row[-1] and witness_truth<=0)))
write('generic_cases.csv',cases); write('generic_trials.csv',trials); write('generic_first_order.csv',slopes)
summary=[]
for budget in (10000,1000000):
    for noise in ('ideal','mild'):
        for arm in ('alternative','null'):
            rr=[r for r in trials if r['budget']==budget and r['noise']==noise and r['arm']==arm]
            row=dict(budget=budget,noise=noise,arm=arm,base_instances=12,pairs=48,draws=len(rr),**{m:sum(r[m] for r in rr) for m in methods},false_witness=sum(r['false_witness'] for r in rr))
            for m in methods[:-1]:
                # Per-base-H means; two ratios and two rotations per matrix, 50 repeats each.
                means=[np.mean([r[m] for r in rr if r['ell']==ell and r['instance']==i]) for ell in (1,2) for i in range(6)]
                row[m+'_cluster_sd']=np.std(means,ddof=1)
            summary.append(row)
write('generic_summary.csv',summary)
# Improved derivative constant, centred full generator, original dimensionless time.
# Find the best h in (0,1] for fixed equally-spaced (Lobatto for p=2,3) nodes.
def raw_eta(ell,k,V,eps,h):
    p=ell+1; kap=np.ptp(k)/2; kc=k-(k.max()+k.min())/2
    A=np.column_stack([(-1j*kc)**j*V[:,0]/factorial(j) for j in range(p)])
    alpha=eigvalsh(A.conj().T@A)[0]
    nodes=np.linspace(-1,1,p); mu=np.sum(abs(np.linalg.inv(np.vander(nodes,N=p,increasing=True))),axis=1)
    q=2*(p*eps+.5*(2*kap*h)**(2*p)/factorial(2*p))
    L=mu*h**(-np.arange(p))*(np.sqrt(q)+(kap*h)**p/factorial(p))
    v=np.sum(L**2)/alpha
    return v+np.sqrt(v)
def opt_eta(ell,k,V,eps):
    f=lambda y:raw_eta(ell,k,V,eps,np.exp(y))
    opt=minimize_scalar(f,bounds=(-45.,0.),method='bounded',options={'xatol':1e-11})
    return min(1.,f(opt.x),f(0.))
with open(OUT/'stability_shots.csv') as g: original=list(csv.DictReader(g))
vr=[]
for ell in (1,2):
    k,psi,V,PV,PW,alpha=setup(ell,True)
    eps=min(float(r['eps_upper']) for r in original if int(r['ell'])==ell)
    threshold=10**brentq(lambda loge:opt_eta(ell,k,V,10**loge)-.5,-35.,0.)
    vr.append(dict(ell=ell,smallest_observed_eps=eps,best_bound_at_smallest_eps=opt_eta(ell,k,V,eps),eps_for_eta_half=threshold))
write('vacuity_audit.csv',vr)
print('Generic study:',len(cases),'pairs;',len(trials),'conditional draws including controls')
for row in summary: print(row)
print('Threshold audit:',vr)
print('First-order max error at z=1e-5:',max(r['abs_error'] for r in slopes if r['z']==1e-5))

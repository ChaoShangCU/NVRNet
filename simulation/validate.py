"""Checks of ramsey_fast against (1) brute-force 2x2 propagation, (2) the original QuTiP code."""
import sys, os, tempfile, time, numpy as np
from scipy.linalg import expm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from simulation.ramsey_fast import ramsey_probability
sx=np.array([[0,1],[1,0]],complex); sy=np.array([[0,-1j],[1j,0]]); sz=np.diag([1.0,-1.0]).astype(complex)
rng=np.random.default_rng(1)

def brute(tau,f_art,A,AN,omega,tp,dc):
    import itertools
    out=np.zeros_like(tau); n=0
    for mN in (-1,0,1):
        for m in itertools.product((-.5,.5),repeat=len(A)):
            d=dc+AN*mN+float(np.dot(m,A)); n+=1
            for k,t in enumerate(tau):
                ph=-2*np.pi*f_art*t
                U1=expm(-1j*np.pi*(d*sz+omega*sx)*tp)
                F=expm(-1j*np.pi*d*sz*t)
                U2=expm(-1j*np.pi*(d*sz+omega*(np.cos(ph)*sx+np.sin(ph)*sy))*tp)
                out[k]+=abs((U2@F@U1)[1,0])**2
    return out/n

tau=np.linspace(0,10,57)
worst=0
for _ in range(6):
    A=rng.uniform(-3,3,rng.integers(0,4)); f=rng.uniform(4,6); om=rng.uniform(2,8); tp=rng.uniform(0.03,0.12); dc=rng.uniform(-1,1)
    worst=max(worst,np.abs(brute(tau,f,A,2.14,om,tp,dc)-ramsey_probability(tau,f,A,2.14,om,tp,dc)).max())
print("1) finite-pulse closed form vs brute-force propagation: max |diff| = %.2e"%worst)

# weak-envelope approximation
A=np.array([0.8,-0.45,0.07,0.05,-0.03]); 
ex=ramsey_probability(tau,5.0,A,omega=3.57,t_pulse=0.07); ap=ramsey_probability(tau,5.0,A[:2],omega=3.57,t_pulse=0.07,A_weak=A[2:])
print("2) weak spins as envelope vs exact: max |diff| = %.2e"%np.abs(ex-ap).max())
# sign invariance
print("3) flipping the sign of every 13C coupling: max |diff| = %.2e"%np.abs(ex-ramsey_probability(tau,5.0,-A,omega=3.57,t_pulse=0.07)).max())

try:
    # optional: the original (v1) QuTiP simulator simulation_N14.py on the Python path; not part of this repository
    import simulation_N14 as old
    from qutip import basis, sigmax
    d=tempfile.mkdtemp(); fn=os.path.join(d,"config_000_analysis.txt")
    C=[873.2,-436.1,118.9]
    open(fn,"w").write("# Columns: x y z r Cij\n"+"".join(f"0 0 0 1 {c:.6e}\n" for c in C))
    t=np.linspace(0,10e-6,25); g=basis(2,0); e=basis(2,1); p2=(-1j*np.pi/4*sigmax()).expm()
    t0=time.time(); y_old=old.ensemble_curve_for_one_analysis_file(fn,t,0,2.14e6,p2,g,e,4.5e6); dt_old=time.time()-t0
    t0=time.time(); y_new=ramsey_probability(t*1e6,4.5,np.array(C)*1e-3,A_N=2.14); dt_new=time.time()-t0
    print("4) ideal-pulse limit vs original QuTiP simulation_N14.py: max |diff| = %.2e"%np.abs(y_old-y_new).max())
    print("   time for 25 points: old %.1f s, new %.4f s  (x%.0f)"%(dt_old,dt_new,dt_old/dt_new))
except ImportError as ex_:
    print("4) skipped (qutip not installed):",ex_)

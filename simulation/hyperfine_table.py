"""
Site-resolved 13C hyperfine table for the NV centre (replaces the point-dipole
assignment in Simulations/Config_gen.py).

Frame: vacancy at the origin, NV symmetry axis = +Z pointing from V to N.
A_par (= A_zz, the secular splitting of the m_s=0 <-> m_s=-1 line) is assigned as

  source 'exp'    families A-O : measured splittings, Dreau et al. PRB 85, 134107 (2012), 20 G column
                                 (A-D independently confirmed by Chambard et al., J-O by El-Ella et al.)
  source 'dft'    families P-Z, on-axis : DFT A_zz, Nizovtsev et al. (C291[NV]H172 cluster)
  source 'dipole' every other site : point dipole evaluated in the *NV* frame

Site positions of the families follow the DFT assignment of Nizovtsev et al.
The assignment of A-H is established; that of I-O is DFT-based and tentative.
"""
from __future__ import annotations
import numpy as np

A_LATT = 3.57            # Angstrom
_BASIS = np.array([[0,0,0],[0,2,2],[2,0,2],[2,2,0],[3,3,3],[3,1,1],[1,3,1],[1,1,3]])

MU0_4PI = 1e-7
HBAR = 1.054571817e-34
GAMMA_E = 2*np.pi*2.8025e10      # rad s^-1 T^-1
GAMMA_C = 2*np.pi*1.0708e7
ALPHA_KHZ_A3 = MU0_4PI*GAMMA_E*GAMMA_C*HBAR*1e27/(2*np.pi)   # ~1.99e4 kHz A^3

# family: (N_sites, Z [A], r_perp [A], A_par [MHz], source)   Z, r_perp = DFT-relaxed positions
FAMILIES = {
 "A": (6,-0.522,3.937, 13.78,"exp"), "B": (3,-2.655,2.972, 12.8,"exp"),
 "C": (3,-2.109,1.487, -9.0,"exp"),  "D": (6,-0.010,2.552, -6.6,"exp"),
 "E": (3,-2.643,1.491,  4.12,"exp"), "F": (6, 1.577,2.562,  4.12,"exp"),
 "G": (6, 0.008,5.166,  2.55,"exp"), "H": (3,-4.242,2.976,  2.09,"exp"),
 "I": (3, 0.005,4.458,  1.13,"exp"), "J": (6,-2.110,3.932, -1.03,"exp"),
 "K1":(3,-2.118,2.985,  0.95,"exp"), "K2":(3,-0.002,4.460,  0.95,"exp"),
 "L": (3,-0.535,2.972,  0.85,"exp"), "M": (3, 2.127,1.460, -0.70,"exp"),
 "N": (6,-0.541,6.467,  0.56,"exp"), "O1":(3,-4.712,4.479,  0.43,"exp"),
 "O2":(3, 3.707,2.983,  0.43,"exp"),
 "P": (6,-2.635,5.355, 0.474,"dft"), "Q": (6,-2.645,3.953, 0.391,"dft"),
 "R": (3, 2.115,2.985,-0.226,"dft"), "S": (3,-0.511,5.942, 0.412,"dft"),
 "T": (3, 3.709,1.504, 0.366,"dft"), "U": (3, 1.578,4.481, 0.286,"dft"),
 "V": (6, 2.105,3.927,-0.209,"dft"), "W": (3,-4.220,1.489,-0.200,"dft"),
 "X": (6,-4.768,2.573, 0.211,"dft"), "Y": (6,-0.522,5.381,-0.228,"dft"),
 "Z1":(3, 4.226,3.001, 0.158,"dft"), "Z2":(3, 1.576,4.447, 0.086,"dft"),
 "axis":(1,-4.734,0.009,0.187,"dft"),
}
A_FIRST_SHELL_MHZ = 130.0


def build_sites(r_max: float = 8.0):
    """Return dict of arrays for every carbon site within r_max of the vacancy (NV frame)."""
    n = int(np.ceil(2*(r_max + 2)/A_LATT)) + 1
    g = np.array([[i,j,k] for i in range(n) for j in range(n) for k in range(n)])*4
    pts = (g[:,None,:] + _BASIS[None,:,:]).reshape(-1,3)*(A_LATT/4.0)
    centre = 0.5*(pts.min(0)+pts.max(0))
    vac = pts[np.argmin(np.linalg.norm(pts-centre,axis=1))]
    pts = pts - vac
    d = np.linalg.norm(pts,axis=1)
    pts, d = pts[d>1e-6], d[d>1e-6]
    iN = np.argmin(d)                      # one nearest neighbour becomes N
    zhat = pts[iN]/d[iN]
    carbon = np.ones(len(pts),bool); carbon[iN]=False
    pts, d = pts[carbon], d[carbon]
    keep = d <= r_max + 1e-9
    pts, d = pts[keep], d[keep]
    first = d < A_LATT*np.sqrt(3)/4 + 1e-5
    fs = pts[first][0]; xhat = fs-(fs@zhat)*zhat; xhat/=np.linalg.norm(xhat); yhat=np.cross(zhat,xhat)
    xyz = np.stack([pts@xhat, pts@yhat, pts@zhat],1)
    Z = xyz[:,2]; rp = np.hypot(xyz[:,0],xyz[:,1])
    phi = np.degrees(np.arctan2(xyz[:,1],xyz[:,0]))%120.0; phi=np.minimum(phi,120-phi); phi[rp<1e-3]=0
    dip = ALPHA_KHZ_A3/d**3*(3*Z**2/d**2-1)            # kHz, NV frame
    # C3v orbits
    orbit = {}
    for i in range(len(xyz)):
        orbit.setdefault((round(Z[i],2),round(rp[i],2),round(phi[i],0)),[]).append(i)
    A = dip.copy(); fam = np.array(["-"]*len(xyz),dtype=object); src = np.array(["dipole"]*len(xyz),dtype=object)
    used=set()
    for name,(nf,zf,rf,a,s) in FAMILIES.items():
        best=None
        for key,idx in orbit.items():
            if len(idx)!=nf or key in used: continue
            dd=np.hypot(key[0]-zf,key[1]-rf)
            if best is None or dd<best[0]: best=(dd,key)
        if best is None or best[0]>0.25: continue      # family lies outside r_max
        used.add(best[1]); idx=orbit[best[1]]
        A[idx]=a*1e3; fam[idx]=name; src[idx]=s
    A[first]=A_FIRST_SHELL_MHZ*1e3; fam[first]="first"; src[first]="exp"
    return dict(xyz=xyz,r=d,A_kHz=A,dipole_kHz=dip,family=fam,source=src,first_shell=first)


if __name__ == "__main__":
    s = build_sites(8.0)
    print("sites within 8 A:",len(s["r"]), " alpha=%.4g kHz A^3"%ALPHA_KHZ_A3)
    for k in ("exp","dft","dipole"): print(f"  source {k:6s}: {np.sum(s['source']==k)} sites")
    a=np.abs(s["A_kHz"][~s["first_shell"]])
    for th in (3000,1000,300,90,30): print(f"  sites with |A| >= {th:5d} kHz: {np.sum(a>=th)}")
    print("  largest remaining point-dipole value: %.0f kHz"%np.abs(s["A_kHz"][s["source"]=="dipole"]).max())

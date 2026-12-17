#!/usr/bin/env python
"""
Size of the neglected anisotropic (non-secular) hyperfine term for the strongly coupled families A-H (reviewer 2d).

For a 13C with hyperfine row (A_zx, A_zy, A_zz) in the NV frame, the m_s = -1 nuclear splitting at low field is
sqrt(A_zz^2 + A_nd^2) with A_nd^2 = A_zx^2 + A_zy^2 [Nizovtsev et al., New J. Phys. 16, 083014 (2014), Eq. (4)],
whereas the simulator uses |A_zz| only. Relative shift of the line:  (sqrt(A_zz^2 + A_nd^2) - |A_zz|) / |A_zz|.

A_zz : A_par of hyperfine_table.FAMILIES (experimental, Dreau 2012)
A_nd : family-averaged DFT value, Table 1 of Nizovtsev 2014 (C291[NV]H172), used as the estimate of A_ani
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.hyperfine_table import FAMILIES

# family: (A_zz, A_nd) in MHz, Nizovtsev 2014 Table 1
NIZOVTSEV = {"A": (12.451, 1.166), "B": (11.386, 1.434), "C": (-8.379, 0.827), "D": (-6.450, 0.931),
             "E": (4.055, 0.826), "F": (3.609, 0.738), "G": (2.281, 0.240), "H": (1.884, 0.208)}

if __name__ == "__main__":
    print("| family | sites | A_zz (MHz, table) | A_nd (MHz, DFT) | sqrt(A_zz^2+A_nd^2) (MHz) | shift (kHz) | relative shift (%) | same with DFT A_zz (%) |")
    print("|---|---|---|---|---|---|---|---|")
    for f, (azz_dft, and_) in NIZOVTSEV.items():
        n, _, _, azz, _ = FAMILIES[f]
        d = np.hypot(azz, and_); d2 = np.hypot(azz_dft, and_)
        print(f"| {f} | {n} | {azz:+.2f} | {and_:.3f} | {d:.3f} | {1e3*(d-abs(azz)):.1f} | {100*(d-abs(azz))/abs(azz):.2f} | {100*(d2-abs(azz_dft))/abs(azz_dft):.2f} |")

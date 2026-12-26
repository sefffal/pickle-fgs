"""Write sections/A3_table.tex: one line for each of the 114 released stars.

Data: release/v1.0 (index.json and the epochs), and Gaia DR4 parallaxes from validation/results/*.json.
"""

import json
import re

from astropy.io import fits

from style import *

HEAD = r"""% Written by figures/make_table.py: do not edit.
\section{The released stars}\label{app:table}

% src: figures/make_table.py, from release/v1.0
Table~\ref{tab:stars} lists the %(n)d stars of the first release. The caveats of each star, all its names and its checksum are in
\texttt{index.json} of the release.

\startlongtable
\setlength{\tabcolsep}{3.5pt}
\begin{deluxetable*}{llrcrccrrrrr}
\tabletypesize{\scriptsize}
\tablecaption{The %(n)d stars of the first release\label{tab:stars}}
\tablehead{
\colhead{Star} & \colhead{Gaia DR4 source} & \colhead{$G$} & \colhead{Grade} & \colhead{Epochs} & \colhead{First--last} & \colhead{Filter} &
\colhead{Refs} & \colhead{$\sigma_{\alpha*}$} & \colhead{$\sigma_\delta$} & \colhead{\plx\ (FGS)} & \colhead{\plx\ (\gaia)} \\
\colhead{} & \colhead{} & \colhead{(mag)} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{(\mas)} & \colhead{(\mas)} &
\colhead{(\mas)} & \colhead{(\mas)}
}
\startdata
"""
TAIL = r"""\enddata
\tablecomments{CSPN: central star of the planetary nebula. Epochs: number of \hst\ orbits with a position. Refs: reference stars used, loosely constrained ones included. Filter: W is \fwide, ND is \fnd.
$\sigma_{\alpha*}$ and $\sigma_\delta$: median stated error of one epoch in right ascension (times $\cos\delta$) and declination. \plx\ (FGS): parallax from a fit of position, proper motion and
parallax to the released epochs alone, without any prior on them; blank where the series is too short to measure it or a companion moves the star ($^b$), because a fit without the companion
is then the wrong model. \plx\ (\gaia): the \gaia\ DR4 value; blank where DR4 gives none.}
\end{deluxetable*}
\setlength{\tabcolsep}{6pt}
"""


def name_tex(s):
    n = re.sub(r"^(alpha|beta|gamma|zeta|eta|kappa|mu)\b", lambda m: rf"$\{m[1]}$", s["name"])
    n = re.sub(r"^eps\b", r"$\\epsilon$", n)
    n = re.sub(r"^ups\b", r"$\\upsilon$", n).replace("central star", "CSPN").replace("ell Car", r"$\ell$ Car")
    return n + ("$^b$" if s["companion"] else "")


def main():
    stars = json.loads((REPO / "release/v1.0/index.json").read_text())["stars"]
    lines, n_plx = [], 0
    for s in stars:
        with fits.open(REPO / "release/v1.0" / s["file"]) as h:
            e = h["EPOCHS"].data
            sx, sy = (np.median(e[c]) for c in ("SIG_X_MAS", "SIG_Y_MAS"))
            first, last = e["JYEAR_TDB"].min(), e["JYEAR_TDB"].max()  # index.json has them rounded already
        g = json.loads((REPO / f"validation/results/{s['file'][:-11]}.json").read_text())
        fgs = r"\nodata" if s["parallax_mas"] is None else rf"${g['pi_mas']:.2f}\pm{g['sigma_mas']:.2f}$"
        gaia = rf"${g['gaia_plx']:.3f}\pm{g['gaia_sig']:.3f}$" if np.isfinite(g["gaia_plx"]) else r"\nodata"
        n_plx += s["parallax_mas"] is not None
        lines.append(" & ".join((name_tex(s), s["gaia_dr4_source_id"], f"{g['gaia_g']:.2f}", s["grade"], str(s["n_epochs"]),
                                 f"{first:.1f}--{last:.1f}", "ND" if s["filters"] == "F5ND" else "W",
                                 str(s["n_reference_stars"]), f"{sx:.1f}", f"{sy:.1f}", fgs, gaia)))
    text = HEAD.replace("%(n)d", str(len(stars))) + " \\\\\n".join(lines) + "\n" + TAIL
    (HERE.parent / "sections/A3_table.tex").write_text(text)
    print(len(stars), "stars,", n_plx, "with an FGS parallax")


if __name__ == "__main__":
    main()

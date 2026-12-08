"""Generate the manuscript figure and the equal-band estimator comparison."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import norm

from .analysis import read_csv
from .experiment import HERE, SIZES, SPANS, METHODS


OUT = HERE / "output"
COLORS = ("#17688B", "#AD5614", "#7D5084")
MARKERS = ("o", "^", "s")
LINES = ("-", (0, (4.5, 2)), (0, (1.5, 1.8)))
INK = "#172B37"
plt.rcParams.update({
    "font.family":"sans-serif", "font.sans-serif":["Arial","DejaVu Sans"],
    "font.size":8.25, "axes.titlesize":9.6, "axes.labelsize":8.25,
    "axes.titlecolor":INK, "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK,
    "xtick.labelsize":7.8, "ytick.labelsize":7.8, "pdf.fonttype":42, "ps.fonttype":42,
    "mathtext.fontset":"dejavusans", "axes.unicode_minus":False,
    "lines.solid_capstyle":"round", "lines.dash_capstyle":"round",
})


def style_axis(ax, title):
    ax.set_title(title, loc="left", weight="bold", pad=6)
    ax.spines[["top","right"]].set_visible(False)
    for side in ("left","bottom"):
        ax.spines[side].set_color("#7D898F")
        ax.spines[side].set_linewidth(.6)
    ax.tick_params(direction="out", length=2.5, width=.65, pad=3)
    ax.grid(axis="y", color="#D9DFE2", linewidth=.52)
    ax.set_axisbelow(True)


def full_scale(ax):
    ax.set_ylim(-2, 102)
    ax.set_yticks([0,25,50,75,100])


def scaled_time(ax):
    ax.set_xlim(.18,1.075)
    ax.set_xticks([.25,.5,1.],["0.25","0.50","1.00"])


def whiskers(ax, x, lo, hi, color, cap, width=.75):
    ax.vlines(x,lo,hi,color=color,lw=width,zorder=2,alpha=.83)
    ax.hlines(lo,x-cap,x+cap,color=color,lw=width,zorder=2,alpha=.83)
    ax.hlines(hi,x-cap,x+cap,color=color,lw=width,zorder=2,alpha=.83)


def wilson(p, n):
    z = norm.ppf(.975)
    denom = 1+z*z/n
    center = (p+z*z/(2*n))/denom
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return np.clip(np.array([center-radius,center+radius]),0,1)


def legend(fig, centers=.52):
    handles = [Line2D([0],[0],marker=m,lw=1.5,ms=4.9,color=c,ls=ls,
                       markerfacecolor="white",markeredgewidth=1.15,label=f"{s}% span")
               for s, c, m, ls in zip(SPANS,COLORS,MARKERS,LINES)]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(centers,.997),
               frameon=False,ncols=3,handlelength=2.15,columnspacing=2.5,
               handletextpad=.55,borderaxespad=.15,fontsize=8.4)


def draw_lines(ax, rows, field, bounds):
    for j,(s, color, mark, line) in enumerate(zip(SPANS,COLORS,MARKERS,LINES)):
        cells = [rows[s,b] for b in range(3)]
        x = np.array([float(r["normalized_budget"]) for r in cells]) + (j-1)*.012
        y = 100*np.array([float(r[field]) for r in cells])
        if bounds:
            lo, hi = np.array([bounds(r) for r in cells]).T*100
            whiskers(ax,x,lo,hi,color,.007,.65)
        ax.plot(x,y,color=color,marker=mark,lw=1.4,ls=line,ms=4.25,
                markerfacecolor="white",markeredgewidth=1.05,zorder=3+j/10)


def save(fig, stem):
    (OUT/"pdf").mkdir(parents=True,exist_ok=True)
    title = ("Blind network recovery as the common gain span shrinks" if stem=="tcns_gain_span"
             else "Three estimators on the same blind gain-span recordings")
    fig.savefig(OUT/"pdf"/(stem+".pdf"), facecolor="white", metadata={"Title":title})
    fig.savefig(OUT/(stem+".png"),dpi=360,facecolor="white")
    plt.close(fig)


def main(table="operating_points.csv", manuscript_figure=None):
    data = {(int(r["n"]),int(r["span"]),int(r["budget"]),r["method"]): r
            for r in read_csv(table)}
    fig, axes = plt.subplots(2,3,figsize=(7.16,4.85))
    fig.subplots_adjust(left=.085,right=.983,top=.874,bottom=.105,wspace=.39,hspace=.62)
    legend(fig)
    for i,(n, ax) in enumerate(zip(SIZES,axes[0])):
        style_axis(ax,f"({chr(97+i)})  {n} nodes")
        rows = {(s,b):data[n,s,b,METHODS[0]] for s in SPANS for b in range(3)}
        draw_lines(ax,rows,"FW_exact",
                   lambda r:(float(r["FW_exact_lo"]),float(r["FW_exact_hi"])))
        scaled_time(ax)
        full_scale(ax)
        if i==0:
            ax.set_ylabel("Graphs recovered exactly (%)")
        if i==1:
            ax.set_xlabel(r"Scaled time  $(T_{\rm ret}/T_{{\rm ret},20})(\Delta g/0.20)^2$",labelpad=4)
    fields = ["FW_fwer","roc_graph","roc_edge"]
    titles = ["(d)  False edges","(e)  At 5% graphwise risk","(f)  At 0.1% edgewise risk"]
    labels = ["Graphs with a false edge (%)","Graphs recovered exactly (%)","Weight-0.40 recall (%)"]
    for ax,field,title,y_label in zip(axes[1],fields,titles,labels):
        style_axis(ax,title)
        ax.set_ylabel(y_label,labelpad=3)
        all_lo, all_hi = [], []
        if field=="FW_fwer":
            ax.axhline(5,color="#475960",lw=.95,ls=(0,(3,2.6)),zorder=1)
        for j,(s,c,m) in enumerate(zip(SPANS,COLORS,MARKERS)):
            data_rows = [data[n,s,2,METHODS[0]] for n in SIZES]
            y = np.array([float(r[field]) for r in data_rows])*100
            if field=="FW_fwer":
                bounds = [wilson(float(r[field]),int(r["graphs"])) for r in data_rows]
            else:
                bounds = [[float(r[field+"_lo"]),float(r[field+"_hi"])] for r in data_rows]
            lo,hi = np.array(bounds).T * 100
            all_lo.extend(lo)
            all_hi.extend(hi)
            x = np.arange(3)+(j-1)*.19
            whiskers(ax,x,lo,hi,c,.055,.85)
            ax.plot(x,y,ls="none",marker=m,color=c,ms=4.7,markerfacecolor="white",
                    markeredgewidth=1.15,zorder=3)
        ax.set_xticks(range(3),SIZES)
        ax.set_xlim(-.42,2.42)
        ax.set_xlabel("Network size (nodes)")
        if field=="FW_fwer":
            top = max(15, 5*np.ceil(max(all_hi)/5))
            ax.set_ylim(-.5,top+1)
            ax.set_yticks(np.arange(0,top+.1,5 if top <=30 else 10))
        elif field=="roc_edge" and min(all_lo) >= 60:
            bottom = min(90,10*np.floor((min(all_lo)-5)/10))
            ax.set_ylim(bottom-.8,100.8)
            ax.set_yticks(np.arange(bottom,101,5 if bottom>=85 else 10))
        else:
            full_scale(ax)
    if manuscript_figure is not None:
        fig.savefig(manuscript_figure, facecolor="white",
                    metadata={"Title":"Blind network recovery as the common gain span shrinks"})
        plt.close(fig)
        return
    save(fig,"tcns_gain_span")

    fig, axes = plt.subplots(2,3,figsize=(7.16,4.66))
    fig.subplots_adjust(left=.088,right=.981,top=.87,bottom=.102,wspace=.26,hspace=.47)
    legend(fig)
    styles = dict(zip(METHODS,("13-frequency fit","One-frequency fit","Bilinear lag fit")))
    for j,method in enumerate(METHODS):
        for i,(field,name) in enumerate([("roc_graph","Graphs recovered exactly (%)"),
                                         ("roc_edge","Weight-0.40 recall (%)")]):
            ax = axes[i,j]
            label = chr(97+j+3*i)
            style_axis(ax,f"({label})  {styles[method]}")
            for idx,(s,c,m,line) in enumerate(zip(SPANS,COLORS,MARKERS,LINES)):
                x = np.arange(3)+(idx-1)*.055
                y = [100*float(data[n,s,2,method][field]) for n in SIZES]
                ax.plot(x,y,ls=line,color=c,marker=m,lw=1.35,ms=4.5,markerfacecolor="white",
                        markeredgewidth=1.)
                if field=="roc_graph":
                    for k,n in enumerate(SIZES):
                        if float(data[n,s,2,method]["roc_graph_risk"]) < .05-1e-9:
                            ax.annotate(r"$\dagger$",(x[k],y[k]),xytext=(0,4.5),
                                        textcoords="offset points",ha="center",fontsize=8,color=c)
            ax.set_xticks(range(3),SIZES)
            ax.set_xlim(-.2,2.2)
            full_scale(ax)
            if j==0:
                ax.set_ylabel(name)
            if i==1:
                ax.set_xlabel("Network size (nodes)")
    save(fig,"tcns_estimators")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help="Use an archived operating-points CSV")
    parser.add_argument("--manuscript-figure", type=Path, help="Save just the primary figure to this PDF")
    options = parser.parse_args()
    main(options.table.resolve() if options.table else "operating_points.csv", options.manuscript_figure)

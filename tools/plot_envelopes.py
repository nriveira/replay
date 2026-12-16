"""Figures of the RMS / Hilbert / CIC replay-filters run (paths inside; adapt to your results folder)."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
S=pd.read_csv('/tmp/work/env1210_summary.csv'); C=pd.read_csv('/tmp/work/env1210_curves.csv')
TXT='#191919'; TX2='#666666'; GRID='#e6e6e6'; BLUE='#257de0'; REF='#666666'
plt.rcParams.update({'font.size':10,'axes.edgecolor':'#bbbbbb','xtick.color':TX2,'ytick.color':TX2,'text.color':TXT,'axes.labelcolor':TXT})
ref=S[S.change=='reference'].iloc[0]; g=lambda ch:S[S.change==ch].iloc[0]
panels=[('Envelope at 30 kHz (Butterworth 2, 150-250 Hz)',[('reference','RMS 2.1 ms\n(as run)'),('RMS 4 ms','RMS 4 ms'),('Hilbert (plugin all-pass), no smoothing','Hilbert\nno smooth'),('Hilbert (plugin all-pass), smooth 4 ms','Hilbert\nsmooth 4'),('Hilbert (FIR 201 taps), smooth 4 ms','Hilbert FIR\n201 taps'),('Rectified envelope (plugin), smooth 4 ms','Rectified\nsmooth 4')]),
        ('CIC decimation first, then band-pass and envelope',[('reference','none\n(as run)'),('CIC 6x4 -> Butter 2 -> RMS','6x4 ->\nButter, RMS'),('CIC 12x2 -> Butter 2 -> RMS','12x2 ->\nButter, RMS'),('CIC 12x4 -> Butter 2 -> RMS','12x4 ->\nButter, RMS'),('CIC 24x4 -> Butter 2 -> RMS','24x4 ->\nButter, RMS'),('CIC 12x4 -> Butter 2 -> Hilbert, smooth 4','12x4 ->\nButter, Hilbert'),('CIC 12x4 -> FIR 61 -> RMS','12x4 ->\nFIR 61, RMS'),('CIC 12x4 -> FIR 101 -> RMS','12x4 ->\nFIR 101, RMS'),('CIC 12x4 -> FIR 101 -> Hilbert, smooth 4','12x4 ->\nFIR 101, Hilbert')])]
fig,axes=plt.subplots(2,2,figsize=(15,7.6),gridspec_kw={'width_ratios':[6,9],'height_ratios':[3,2]},sharey='row')
for j,(title,items) in enumerate(panels):
    a,b=axes[0,j],axes[1,j]
    for i,(ch,lab) in enumerate(items):
        r=g(ch); col=REF if ch=='reference' else BLUE
        a.plot([i,i],[100*r.d_recall_ci_lo,100*r.d_recall_ci_hi],color=col,lw=2,solid_capstyle='round',zorder=2)
        a.scatter([i],[100*r.d_recall_at_ref_rate],s=64,color=col,edgecolor='white',linewidth=2,zorder=3)
        if ch!='reference': a.annotate(f"{100*r.d_recall_at_ref_rate:+.1f}",(i,100*r.d_recall_ci_hi),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8.5,color=TX2)
        b.scatter([i],[r.at_ref_rate_latency_ms],s=64,color=col,edgecolor='white',linewidth=2,zorder=3)
        b.scatter([i],[r.delay_filter_ms],s=56,facecolor='white',edgecolor=col,linewidth=2,zorder=3)
    for ax in (a,b):
        ax.set_xticks(range(len(items))); ax.set_xticklabels([l for _,l in items],fontsize=8.5)
        ax.grid(axis='y',color=GRID); ax.set_axisbelow(True)
        for s in ('top','right'): ax.spines[s].set_visible(False)
    a.axhline(0,color=TX2,lw=1,zorder=1); a.set_title(title,loc='left',fontsize=11,pad=8)
axes[0,0].set_ylabel('Change in recall vs as run\n(percentage points, 95% CI)'); axes[1,0].set_ylabel('Milliseconds')
h=[Line2D([],[],marker='o',ls='',ms=8,color=BLUE,markeredgecolor='white',label='Median latency from labelled ripple start'),
   Line2D([],[],marker='o',ls='',ms=8,markerfacecolor='white',markeredgecolor=BLUE,mew=2,label='Band-pass group delay at 194 Hz'),
   Line2D([],[],marker='o',ls='',ms=8,color=REF,markeredgecolor='white',label='As run: Butterworth 2, 150-250 Hz, RMS 64 samples, 30 kHz')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.01))
fig.suptitle("RMS vs Hilbert envelope, and a CIC front end, read at the plugin's own trigger rate (52 false-or-unreviewed per min)",x=0.01,ha='left',fontsize=13)
fig.text(0.01,0.935,f"U1 2026-12-10, raw A_CH6, 73 hand-labelled ripples. As-run recall {100*ref.at_ref_rate_recall:.0f}%. CIC RxN: N stages decimating 30 kHz by R (12 -> 2.5 kHz). CI: paired 60 s block bootstrap.",fontsize=9.5,color=TX2)
fig.tight_layout(rect=(0,0.05,1,0.92)); fig.savefig('/tmp/work/fig/envelopes_cic_effects.png',dpi=200)
fig,ax=plt.subplots(figsize=(8.5,5.2))
for ch,lab,col in [('reference','As run: RMS at 30 kHz',REF),('Hilbert (plugin all-pass), smooth 4 ms','Hilbert, smooth 4 ms, 30 kHz','#f47230'),('CIC 12x4 -> Butter 2 -> RMS','CIC 12x4 -> Butterworth -> RMS, 2.5 kHz',BLUE),('CIC 12x4 -> FIR 101 -> RMS','CIC 12x4 -> FIR 101 -> RMS, 2.5 kHz','#00b894')]:
    d=C[C.change==ch].sort_values('fp_per_min_upper')
    ax.plot(d.fp_per_min_upper,100*d.recall,color=col,lw=2,marker='o',ms=6,mec='white',mew=1.5,label=lab)
ax.axvline(51.8,color=TX2,lw=1,ls=(0,(3,3))); ax.text(54,4,"plugin's rate\nas run",color=TX2,fontsize=9)
ax.set_xscale('log'); ax.set_xlabel('False-or-unreviewed triggers per minute'); ax.set_ylabel('Recall of hand-labelled ripples (%)')
ax.grid(color=GRID); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.legend(frameon=False,loc='upper left'); ax.set_title('Recall against trigger rate, thresholds 1.5 to 8 SD',loc='left',fontsize=12)
fig.tight_layout(); fig.savefig('/tmp/work/fig/envelopes_cic_curves.png',dpi=200)

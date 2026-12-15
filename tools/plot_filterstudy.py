"""Figures of a replay-filters run: uv run --with pandas --with matplotlib python tools/plot_filterstudy.py <summary.csv> <curves.csv> <out dir>"""
import sys
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=pd.read_csv(sys.argv[1]); C=pd.read_csv(sys.argv[2]); OUT=sys.argv[3]
TXT='#191919'; TX2='#666666'; GRID='#e6e6e6'; BLUE='#257de0'; REF='#666666'
plt.rcParams.update({'font.size':10,'axes.edgecolor':'#bbbbbb','axes.labelcolor':TXT,'xtick.color':TX2,'ytick.color':TX2,'text.color':TXT,'font.family':'DejaVu Sans'})
ref=S[S.change=='reference'].iloc[0]
def get(ch): return S[S.change==ch].iloc[0]
panels=[('Low band edge (Hz)',[('lo=100','100'),('lo=120','120'),('lo=130','130'),('lo=140','140'),('reference','150'),('lo=160','160'),('lo=180','180')]),
        ('High band edge (Hz)',[('hi=200','200'),('hi=225','225'),('reference','250'),('hi=275','275'),('hi=300','300'),('hi=350','350')]),
        ('IIR family and order',[('filter=iir:butter:1','Butter 1'),('reference','Butter 2'),('filter=iir:butter:3','Butter 3'),('filter=iir:butter:4','Butter 4'),('filter=iir:butter:6','Butter 6'),('filter=iir:ellip:2','Ellip 2'),('filter=iir:ellip:4','Ellip 4'),('filter=iir:cheby2:2','Cheby II 2'),('filter=iir:cheby2:4','Cheby II 4')]),
        ('FIR taps (linear / minimum phase)',[('reference','IIR ref'),('filter=fir:51','51'),('filter=fir:101','101'),('filter=fir:151','151'),('filter=fir:301','301'),('filter=fir:151:min','151 min'),('filter=fir:301:min','301 min')])]
fig,axes=plt.subplots(2,4,figsize=(15,7.2),gridspec_kw={'width_ratios':[7,6,9,7],'height_ratios':[3,2]},sharey='row')
for j,(title,items) in enumerate(panels):
    a=axes[0,j]; b=axes[1,j]; x=np.arange(len(items))
    for i,(ch,lab) in enumerate(items):
        r=get(ch); isref=ch=='reference'; col=REF if isref else BLUE
        y=100*r.d_recall_at_ref_rate; lo=100*r.d_recall_ci_lo; hi=100*r.d_recall_ci_hi
        a.plot([i,i],[lo,hi],color=col,lw=2,solid_capstyle='round',zorder=2)
        a.scatter([i],[y],s=64,color=col,edgecolor='white',linewidth=2,zorder=3)
        b.scatter([i],[r.at_ref_rate_latency_ms],s=64,color=col,edgecolor='white',linewidth=2,zorder=3)
        b.scatter([i],[r.delay_filter_ms],s=56,facecolor='white',edgecolor=col,linewidth=2,zorder=3)
    for ax in (a,b):
        ax.set_xticks(x); ax.set_xticklabels([l for _,l in items],rotation=35 if j>=2 else 0,ha='right' if j>=2 else 'center')
        ax.grid(axis='y',color=GRID,lw=1); ax.set_axisbelow(True)
        for s in ('top','right'): ax.spines[s].set_visible(False)
    a.axhline(0,color=TX2,lw=1,zorder=1)
    a.set_title(title,loc='left',fontsize=11,color=TXT,pad=8)
axes[0,0].set_ylabel('Change in recall vs reference\n(percentage points, 95% CI)')
axes[1,0].set_ylabel('Milliseconds')
from matplotlib.lines import Line2D
h=[Line2D([],[],marker='o',ls='',ms=8,color=BLUE,markeredgecolor='white',label='Median latency from labelled ripple start'),
   Line2D([],[],marker='o',ls='',ms=8,markerfacecolor='white',markeredgecolor=BLUE,mew=2,label='Filter group delay at band centre'),
   Line2D([],[],marker='o',ls='',ms=8,color=REF,markeredgecolor='white',label='Reference: 2nd-order Butterworth 150-250 Hz (as run)')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.01))
fig.suptitle(f"What each filter change does to recall and latency, read at the plugin's own trigger rate ({ref['meta.reference_rate_per_min']:.0f} false-or-unreviewed per min)",x=0.01,ha='left',fontsize=13,color=TXT)
fig.text(0.01,0.935,f"U1 2026-12-10, raw A_CH6, 73 hand-labelled ripples. Reference recall {100*ref.at_ref_rate_recall:.0f}%. One change at a time, plugin's 64-sample RMS, 20-sample blocks. CI: paired 60 s block bootstrap.",fontsize=9.5,color=TX2)
fig.tight_layout(rect=(0,0.05,1,0.92))
fig.savefig(OUT+'/filters_effects.png',dpi=200)

# curves
fig,ax=plt.subplots(figsize=(8.5,5.2))
sel=[('reference','Butterworth 2, 150-250 Hz (reference)',REF),('filter=iir:butter:4','Butterworth 4','#f47230'),('filter=fir:301','FIR 301 taps','#00b894'),('lo=140','Butterworth 2, 140-250 Hz',BLUE)]
for ch,lab,col in sel:
    d=C[C.change==ch].sort_values('fp_per_min_upper')
    ax.plot(d.fp_per_min_upper,100*d.recall,color=col,lw=2,marker='o',ms=6,mec='white',mew=1.5,label=lab)
ax.axvline(ref['meta.reference_rate_per_min'],color=TX2,lw=1,ls=(0,(3,3)))
ax.text(ref['meta.reference_rate_per_min']+3,4,"plugin's rate\nas run",color=TX2,fontsize=9)
ax.set_xlabel('False-or-unreviewed triggers per minute'); ax.set_ylabel('Recall of hand-labelled ripples (%)')
ax.set_xscale('log'); ax.grid(color=GRID,lw=1); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.legend(frameon=False,loc='upper left')
ax.set_title('Recall against trigger rate, thresholds 1.5 to 8 SD',loc='left',fontsize=12)
fig.tight_layout(); fig.savefig(OUT+'/filters_curves.png',dpi=200)

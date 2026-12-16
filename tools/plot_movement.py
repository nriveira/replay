"""Figures for the movement-gate study (replay-filters with [filters] gates): effects at the reference rate, and recall/precision vs trigger rate."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys
# usage: python tools/plot_movement.py <summary.csv> <curves.csv> <out_dir>
S=pd.read_csv(sys.argv[1]); C=pd.read_csv(sys.argv[2]); OUT=sys.argv[3]
TXT='#191919'; TX2='#666666'; GRID='#e6e6e6'; BLUE='#257de0'; REF='#666666'
plt.rcParams.update({'font.size':10,'axes.edgecolor':'#bbbbbb','xtick.color':TX2,'ytick.color':TX2,'text.color':TXT,'axes.labelcolor':TXT})
ref=S[S.change=='reference'].iloc[0]; g=lambda ch:S[S.change==ch].iloc[0]
R=('reference','none\n(as run)')
panels=[('Accelerometer (plugin veto)\nmean dynamic |a|, m/s²',[R,('gate=acc:500:1.2','1.2\n(plugin)'),('gate=acc:500:2.4','2.4'),('gate=acc:500:3.6','3.6'),('gate=acc:500:5.0','5.0'),('gate=acc:200:3.6','3.6\n200 ms')]),
        ('Gyroscope\nmean |ω|, deg/s, 200 ms',[R,('gate=gyro:200:40','40'),('gate=gyro:200:80','80'),('gate=gyro:200:120','120'),('gate=gyro:200:200','200')]),
        ('Acceleration SD\nm/s², 300 ms',[R,('gate=accsd:300:0.5','0.5'),('gate=accsd:300:1.0','1.0'),('gate=accsd:300:2.0','2.0')]),
        ('Jerk\nm/s³, 200 ms',[R,('gate=jerk:200:60','60'),('gate=jerk:200:120','120'),('gate=jerk:200:250','250')]),
        ('Combinations, hangover,\nCIC front end',[R,('gate=acc:500:3.6|gyro:200:120','acc 3.6 |\ngyro 120'),('gate=acc:500:3.6|hang:300','acc 3.6\n+300 ms'),('gate=gyro:200:120|hang:300','gyro 120\n+300 ms'),('gate=acc:500:2.4|gyro:200:80|hang:300','a2.4|g80\n+300 ms'),('CIC 12x4 front end, no gate','CIC,\nno gate'),('CIC 12x4 + gate gyro:200:120','CIC +\ngyro 120'),('CIC 12x4 + gate acc:500:3.6','CIC +\nacc 3.6')])]
fig,axes=plt.subplots(2,5,figsize=(17,7.8),gridspec_kw={'width_ratios':[6,5,4,4,8]},sharey='row')
for j,(title,items) in enumerate(panels):
    a,b=axes[0,j],axes[1,j]
    for i,(ch,lab) in enumerate(items):
        r=g(ch); col=REF if ch=='reference' else BLUE; hollow=not r.at_ref_rate_in_range
        for ax,y,lo,hi in ((a,r.d_recall_at_ref_rate,r.d_recall_ci_lo,r.d_recall_ci_hi),(b,r.d_precision_at_ref_rate,r.d_precision_ci_lo,r.d_precision_ci_hi)):
            ax.plot([i,i],[100*lo,100*hi],color=col,lw=2,solid_capstyle='round',zorder=2)
            ax.scatter([i],[100*y],s=64,facecolor='white' if hollow else col,edgecolor=col if hollow else 'white',linewidth=2,zorder=3)
    for ax in (a,b):
        ax.set_xticks(range(len(items))); ax.set_xticklabels([l for _,l in items],fontsize=8.3)
        ax.grid(axis='y',color=GRID); ax.set_axisbelow(True); ax.axhline(0,color=TX2,lw=1,zorder=1)
        for s in ('top','right'): ax.spines[s].set_visible(False)
    a.set_title(title,loc='left',fontsize=10.5,pad=8)
axes[0,0].set_ylabel('Change in recall\n(percentage points, 95% CI)'); axes[1,0].set_ylabel('Change in precision on reviewed\n(percentage points, 95% CI)')
h=[Line2D([],[],marker='o',ls='',ms=8,color=BLUE,markeredgecolor='white',label='Gate, read at 52 false-or-unreviewed triggers / min'),
   Line2D([],[],marker='o',ls='',ms=8,markerfacecolor='white',markeredgecolor=BLUE,mew=2,label='Cannot reach that rate even at 1 SD (read at 1 SD instead)'),
   Line2D([],[],marker='o',ls='',ms=8,color=REF,markeredgecolor='white',label='As run: no movement gate')]
fig.legend(handles=h,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.01))
fig.suptitle("Movement gates from the IMU: recall and precision at the plugin's own trigger rate",x=0.01,ha='left',fontsize=13)
fig.text(0.01,0.935,f"U1 2026-12-10, 73 hand-labelled ripples; ripple path as run (Butterworth 2, 150-250 Hz, RMS 64 samples). Reference recall {100*ref.at_ref_rate_recall:.0f}%, precision {100*ref.at_ref_rate_precision:.0f}%. Gates add no latency; under 25 operations per IMU sample (100 Hz).",fontsize=9.5,color=TX2)
fig.tight_layout(rect=(0,0.05,1,0.92)); fig.savefig(OUT+'/movement_gates_effects.png',dpi=200)
fig,ax=plt.subplots(figsize=(8.5,5.2))
for ch,lab,col in [('reference','No gate (as run)',REF),('gate=acc:500:1.2','Plugin accelerometer veto, 1.2 m/s²','#f47230'),('gate=gyro:200:200','Gyro 200 deg/s','#00b894'),('gate=gyro:200:120','Gyro 120 deg/s',BLUE)]:
    d=C[C.change==ch].sort_values('fp_per_min_upper')
    ax.plot(d.fp_per_min_upper,100*d.recall,color=col,lw=2,marker='o',ms=6,mec='white',mew=1.5,label=lab)
ax.axvline(51.8,color=TX2,lw=1,ls=(0,(3,3))); ax.text(54,4,"plugin's rate\nas run",color=TX2,fontsize=9)
ax.set_xscale('log'); ax.set_xlabel('False-or-unreviewed triggers per minute'); ax.set_ylabel('Recall of hand-labelled ripples (%)')
ax.grid(color=GRID); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.legend(frameon=False,loc='upper left'); ax.set_title('Recall against trigger rate, thresholds 1 to 8 SD',loc='left',fontsize=12)
fig.tight_layout(); fig.savefig(OUT+'/movement_gates_curves.png',dpi=200)

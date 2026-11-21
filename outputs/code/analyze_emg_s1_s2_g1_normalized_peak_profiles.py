from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
root=Path(__file__).resolve().parents[2]
data=root/'data_cache/emg_ninapro'; out=root/'outputs/visuals'; code=root/'outputs/code'
subjects={}
for s in ('S1','S2'):
 d=loadmat(data/f'{s}_A1_E1.mat'); emg=np.asarray(d['emg'],float); labels=np.asarray(d['restimulus']).ravel(); reps=np.asarray(d['rerepetition']).ravel()
 ids=sorted(int(r) for r in np.unique(reps[(labels==1)&(reps>0)]))
 peak=np.stack([emg[(labels==1)&(reps==r)].max(axis=0) for r in ids])
 norm=peak/peak.max(axis=1,keepdims=True)
 subjects[s]=(ids,peak,norm)
summary={}
for s,(ids,peak,norm) in subjects.items():
 low=(norm<.2).sum(axis=1); high=(norm>=.7).sum(axis=1)
 summary[s]={
  'n_repetitions':len(ids),
  'per_rep_count_channels_below_20pct_of_own_rep_max':[int(x) for x in low],
  'below_20pct_min_median_max':[int(low.min()),float(np.median(low)),int(low.max())],
  'per_rep_count_channels_at_least_70pct_of_own_rep_max':[int(x) for x in high],
  'at_least_70pct_min_median_max':[int(high.min()),float(np.median(high)),int(high.max())],
  'normalized_peak_channel_profiles':norm.tolist(),
  'raw_peak_profiles':peak.tolist(),
 }
# chart normalized relative peaks
fig,axs=plt.subplots(1,2,figsize=(13,5),sharey=True,constrained_layout=True)
for ax,s in zip(axs,('S1','S2')):
 ids,peak,norm=subjects[s]
 im=ax.imshow(norm,origin='lower',aspect='auto',vmin=0,vmax=1,cmap='viridis')
 ax.set(title=f'{s} · G1 normalized peak per repetition',xlabel='Channel',xticks=np.arange(10),xticklabels=np.arange(1,11),yticks=np.arange(len(ids)),yticklabels=ids)
 ax.set_ylabel('Repetition')
fig.colorbar(im,ax=axs,label='Channel peak ÷ highest channel peak in that repetition')
fig.suptitle('Gesture 1 · relative channel activation (each repetition scaled independently)')
plot=out/'emg_s1_s2_g1_normalized_peak_profiles.png'; fig.savefig(plot,dpi=180); plt.close(fig)
# counts distribution plot
fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for ax,s in zip(axs,('S1','S2')):
 ids,peak,norm=subjects[s]; lo=(norm<.2).sum(axis=1); hi=(norm>=.7).sum(axis=1)
 ax.plot(ids,lo,'o-',label='<20% of rep max'); ax.plot(ids,hi,'s-',label='≥70% of rep max')
 ax.set(title=s,xlabel='Repetition',ylabel='Number of channels (out of 10)',xticks=ids,ylim=(0,10)); ax.grid(alpha=.25); ax.legend()
fig.suptitle('Counts after within-repetition channel normalization')
counts=out/'emg_s1_s2_g1_normalized_activation_counts.png'; fig.savefig(counts,dpi=180); plt.close(fig)
report={'definition':'For each subject and G1 repetition, calculate each channel peak envelope, then divide all 10 channel peaks by the largest peak in that same repetition. Thus values are relative to that repetition; absolute scale is removed. Low count: normalized peak <0.20; high count: >=0.70.', 'subjects':summary,'plots':{'normalized_profiles':str(plot),'activation_counts':str(counts)},'caveat':'Only two subjects and one gesture. Per-repetition normalization can hide global signal amplitude differences; the thresholds are descriptive.'}
path=code/'emg_s1_s2_g1_normalized_peak_comparison.json'; path.write_text(json.dumps(report,indent=2))
print(json.dumps({'summary':{s:{k:v for k,v in q.items() if 'per_rep_count' in k or 'min_median_max' in k} for s,q in summary.items()},'plots':[str(plot),str(counts)],'report':str(path)},indent=2))

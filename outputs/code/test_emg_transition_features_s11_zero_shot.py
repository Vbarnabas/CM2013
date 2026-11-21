"""Strict no-calibration S11 test; all S11 data used only for scoring windows."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score)
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
DATA=ROOT/'data_cache'/'emg_ninapro'; VISUALS=ROOT/'outputs'/'visuals'
sys.path.insert(0,str(ROOT/'tracks'))
from adapter import Recording, default_baseline
from emg_ninapro import EMGNinaproTrack

def load_record(s, track):
    d=loadmat(DATA/f'{s}_A1_E1.mat'); emg=np.asarray(d['emg'],float)
    labels=np.asarray(d['restimulus']).ravel(); reps=np.asarray(d['rerepetition']).ravel()
    wins=[]; labs=[]; rs=[]; gest={int(x[1:]) for x in track.meta.classes}
    for start in range(0,len(emg)-19,15):
        ll=labels[start:start+20]; rr=reps[start:start+20]; g=int(ll[0])
        if g in gest and np.all(ll==g) and np.all(rr==rr[0]) and rr[0]>0:
            wins.append(emg[start:start+20]); labs.append(f'g{g:02d}'); rs.append(int(rr[0]))
    return Recording(group=s,fs=100.,epochs={'emg':np.asarray(wins)},labels=np.asarray(labs),meta={'rep':np.asarray(rs)})

def features(rec, track):
    rep=np.asarray(rec.meta['rep']); keep=np.isin(rep,np.arange(3,11))
    windows=np.asarray(rec.epochs['emg'])[keep]; y=np.asarray(rec.labels)[keep]
    sub=Recording(group=rec.group,fs=rec.fs,epochs={'emg':windows},labels=y,meta={'rep':rep[keep]})
    X,_,_=track.extract_features(sub)
    n,ns,nc=windows.shape; t=np.arange(ns)/rec.fs; tc=t-t.mean()
    slope=np.einsum('t,ntc->nc',tc,windows)/np.dot(tc,tc)
    max_ix=windows.argmax(axis=1); peak=windows.max(axis=1); rise=peak-windows[:,0,:]
    low=windows.min(axis=1); threshold=low+.5*(peak-low); above=windows>=threshold[:,None,:]
    width=np.zeros((n,nc)); edge=np.zeros((n,nc),bool)
    for i in range(n):
        for c in range(nc):
            k=int(max_ix[i,c]); left=right=k
            while left>0 and above[i,left-1,c]: left-=1
            while right<ns-1 and above[i,right+1,c]: right+=1
            width[i,c]=(right-left+1)/rec.fs; edge[i,c]=(left==0 or right==ns-1)
    return X,slope,width,y,float(edge.mean())

def main():
    track=EMGNinaproTrack()
    train_subjects=[f'S{i}' for i in range(1,11)]
    train={s:features(load_record(s,track),track) for s in train_subjects}
    test=features(load_record('S11',track),track)
    X0=np.vstack([train[s][0] for s in train_subjects]); ytrain=np.concatenate([train[s][3] for s in train_subjects])
    S=np.vstack([train[s][1] for s in train_subjects]); W=np.vstack([train[s][2] for s in train_subjects])
    Xte,Ste,Wte,yte,edge=test
    variants={
      'baseline_50':(X0,Xte),
      'baseline_plus_slope_60':(np.column_stack([X0,S]),np.column_stack([Xte,Ste])),
      'baseline_plus_peak_width_60':(np.column_stack([X0,W]),np.column_stack([Xte,Wte])),
      'baseline_plus_both_70':(np.column_stack([X0,S,W]),np.column_stack([Xte,Ste,Wte]))}
    classes=np.asarray(track.meta.classes); results={}
    for name,(tr,te) in variants.items():
        model=default_baseline(seed=0,imbalance='balanced').fit(tr,ytrain)
        pred=model.predict(te); cm=confusion_matrix(yte,pred,labels=classes)
        results[name]={
          'macro_f1':float(f1_score(yte,pred,labels=classes,average='macro',zero_division=0)),
          'accuracy':float(accuracy_score(yte,pred)),
          'balanced_accuracy':float(balanced_accuracy_score(yte,pred)),
          'cohens_kappa':float(cohen_kappa_score(yte,pred)),
          'per_gesture_recall':{str(g):float(v) for g,v in zip(classes,recall_score(yte,pred,labels=classes,average=None,zero_division=0))},
          'confusion_matrix':cm.tolist(), 'n_test_windows':int(len(yte))}
        print(f'Completed no-calibration S11 test: {name}',flush=True)
    names=list(variants); labels=['Baseline','+ Slope','+ Peak width','+ Both']
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),constrained_layout=True)
    x=np.arange(4); f1=[results[n]['macro_f1'] for n in names]; ba=[results[n]['balanced_accuracy'] for n in names]
    axes[0].bar(x-.18,f1,.36,label='Macro-F1',color='#4C78A8'); axes[0].bar(x+.18,ba,.36,label='Balanced accuracy',color='#F58518')
    axes[0].set_xticks(x,labels,rotation=15,ha='right'); axes[0].set_title('S11 no-calibration metrics'); axes[0].legend(); axes[0].grid(axis='y',alpha=.2)
    for n,label in zip(names,labels): axes[1].plot(np.arange(len(classes)),list(results[n]['per_gesture_recall'].values()),marker='o',label=label)
    axes[1].set_xticks(np.arange(len(classes)),[str(c).replace('g','') for c in classes]); axes[1].set_xlabel('Gesture'); axes[1].set_ylabel('Recall'); axes[1].set_title('S11 per-gesture recall'); axes[1].grid(alpha=.25); axes[1].legend()
    fig.suptitle('Strict zero-shot S11 · trained on S1–S10 · no S11 calibration')
    VISUALS.mkdir(parents=True,exist_ok=True); plot=VISUALS/'emg_transition_features_s11_zero_shot.png'; fig.savefig(plot,dpi=180); plt.close(fig)
    delta={n:float(results[n]['macro_f1']-results['baseline_50']['macro_f1']) for n in names[1:]}
    report={
      'dataset':'Ninapro DB1 E1; S1-S10 train; S11 test only',
      'protocol':'Strict zero-shot S11. No S11 examples, labels, calibration, normalization statistics, feature scaling, feature selection, or tuning used for fitting. S11 reps 1-2 are excluded; reps 3-10 are test-only. Training uses only reps 3-10 from S1-S10. Model scaler is fit on S1-S10 training windows only.',
      'normalisation':'No per-subject RMS calibration. Raw rectified EMG envelope; the baseline still includes per-window RMS as one of its 50 features.',
      'model':'Balanced 200-tree random forest, seed 0; 12 gesture labels. Baseline 50 features plus optional 10 per-channel slopes, 10 per-channel local peak-width values, or both.',
      'feature_definitions':{'slope':'signed least-squares trend across a 200 ms window, per channel','peak_width':'duration around each local maximum above half the within-window min-to-max range; 200 ms window may censor it'},
      'n_train_windows':int(len(ytrain)),'n_test_windows':int(len(yte)),
      'peak_width_edge_touch_fraction_s11':edge,'results':results,'macro_f1_change_vs_baseline':delta,
      'plot':str(plot),'limitation':'One held-out subject is a case result, not a population estimate. S23-S27 were not used.'}
    out=HERE/'emg_transition_features_s11_zero_shot.json'; out.write_text(json.dumps(report,indent=2))
    print(json.dumps({'results':{n:{k:v for k,v in r.items() if k in ('macro_f1','accuracy','balanced_accuracy','cohens_kappa')} for n,r in results.items()},'macro_f1_change_vs_baseline':delta,'edge_touch_fraction':edge,'n_train_windows':len(ytrain),'n_test_windows':len(yte),'plot':str(plot),'report':str(out)},indent=2))
if __name__=='__main__': main()

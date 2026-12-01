"""Create grayscale DQN figures from all complete 600-episode CSV logs.
Run from project root: python make_training_figures.py
"""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('results'); OUT=ROOT/'report_figures'; OUT.mkdir(parents=True,exist_ok=True)
BASE={'learning_rate':0.0003,'replay_capacity':10000,'hidden_units':128,'use_replay':True,'use_target_network':True}

def boolval(v):return str(v).strip().lower() in ('true','1','yes')
def setting(d,path):
 p=path.as_posix().lower()
 if '/no_replay/' in p:return 'Ablation','No replay (batch 1)'
 if '/no_target_network/' in p:return 'Ablation','No target network'
 if '/learning_rate/' in p:return 'Learning rate',f"{float(d.learning_rate.iloc[0]):g}"
 if '/replay_capacity/' in p:return 'Replay capacity',f"{int(d.replay_capacity.iloc[0]):,}"
 if '/network_size/' in p:return 'Network size',str(int(d.hidden_units.iloc[0]))
 return 'Baseline','Full DQN'

def moving(y,w=50):return pd.Series(y,dtype=float).rolling(w,min_periods=w).mean().to_numpy()

runs={}; seen=set()
for path in sorted(ROOT.rglob('training_log.csv')):
 d=pd.read_csv(path)
 if len(d)!=600 or not {'episode','duration','mean_training_loss'}.issubset(d.columns):continue
 group,label=setting(d,path); seed=int(path.parent.name.split('_')[-1]); key=(group,label,seed)
 if key in seen:
  print('Duplicate skipped:',path);continue
 seen.add(key);runs[key]=d
print('Complete unique runs:',len(runs))
if len(runs)<25:print('WARNING: fewer than expected 30 runs')

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
styles=['-','--',':','-.']; grays=['0.08','0.35','0.58','0.76']

def plot_group(group,filename,loss=False):
 labels=sorted({k[1] for k in runs if k[0]==group})
 if group!='Baseline':labels=['Full DQN']+labels
 fig,ax=plt.subplots(figsize=(10,5.5))
 for i,label in enumerate(labels):
  matching=[d for (g,l,s),d in runs.items() if (g==group and l==label) or (label=='Full DQN' and g=='Baseline')]
  if not matching:continue
  vals=[]
  for d in matching:
   raw=d.mean_training_loss.to_numpy(dtype=float) if loss else d.duration.to_numpy(dtype=float)
   vals.append(moving(raw))
  arr=np.vstack(vals)
  mean=np.array([np.nanmean(arr[:,j]) if np.isfinite(arr[:,j]).any() else np.nan for j in range(arr.shape[1])])
  sd=np.array([np.nanstd(arr[:,j],ddof=1) if np.isfinite(arr[:,j]).sum()>1 else 0 for j in range(arr.shape[1])])
  x=np.arange(1,len(mean)+1)
  ax.plot(x,mean,color=grays[i%len(grays)],linestyle=styles[i%len(styles)],linewidth=2,label=f'{label} (n={len(arr)})')
  if len(arr)>1:ax.fill_between(x,mean-sd,mean+sd,color=grays[i%len(grays)],alpha=.10)
 ax.set(title=f'{group}: 50-episode moving averages',xlabel='Training episode',ylabel='Mean training loss' if loss else 'Episode return (steps)')
 if not loss:ax.set_ylim(0,520);ax.axhline(500,color='0.7',lw=.8)
 ax.grid(color='0.88',linewidth=.5);ax.legend(frameon=False,fontsize=9)
 fig.tight_layout();fig.savefig(OUT/filename,dpi=300);plt.close(fig)

for group,file in [('Baseline','01_baseline_learning.png'),('Ablation','03_ablation_learning.png'),('Learning rate','04_learning_rate.png'),('Replay capacity','05_replay_capacity.png'),('Network size','06_network_size.png')]:plot_group(group,file)
plot_group('Baseline','02_baseline_loss.png',loss=True)

rows=[]
for (g,l,s),d in sorted(runs.items()):
 rows.append(dict(group=g,configuration=l,seed=s,final200_mean=float(d.duration.tail(200).mean()),final200_sd_within_seed=float(d.duration.tail(200).std(ddof=1)),overall_mean=float(d.duration.mean()),mean_training_loss=float(d.mean_training_loss.mean())))
pd.DataFrame(rows).to_csv(OUT/'per_seed_statistics.csv',index=False)
summary=pd.DataFrame(rows).groupby(['group','configuration'],as_index=False).agg(mean_final200=('final200_mean','mean'),sd_across_seeds=('final200_mean','std'),n_seeds=('seed','count'))
summary.to_csv(OUT/'configuration_summary.csv',index=False)
fig,ax=plt.subplots(figsize=(11,6.5));labels=[]
for i,r in summary.iterrows():
 label=f"{r['group']}: {r['configuration']}";labels.append(label)
 ax.errorbar(r.mean_final200,i,xerr=r.sd_across_seeds,fmt='o',color='black',capsize=3)
 for x in pd.DataFrame(rows).query('group==@r.group and configuration==@r.configuration').final200_mean:
  ax.plot(x,i,'x',color='0.55',markersize=6)
ax.set_yticks(np.arange(len(labels)),labels);ax.invert_yaxis();ax.set_xlim(0,525)
ax.set_xlabel('Mean episode return, final 200 training episodes');ax.grid(axis='x',color='0.88');fig.tight_layout();fig.savefig(OUT/'07_final200_summary.png',dpi=300);plt.close(fig)
print('Saved figures and CSV summaries in',OUT.resolve())

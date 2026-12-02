import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--final', type=Path, required=True)
p.add_argument('--train', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
read = lambda path: json.loads(path.read_text(encoding='utf-8-sig'))
m = read(a.final/'manifest.json')
t = read(a.train/'manifest.json')
rows = [json.loads(line) for line in (a.final/'episodes.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
assert m['split']=='test' and t['split']=='train'
assert m['simulator_commit']==t['simulator_commit'] and m['sim']==t['sim']
assert (m['hand_tuned_margin'],m['hand_tuned_threshold']) == (0.15,0.75)
policies = ['NeverAsk','PeriodicAsk3','AlwaysAskDrive','AlwaysAskWait','ConfidenceThreshold0.5','HandTunedRule']
labels = ['NeverAsk','PeriodicAsk3','AlwaysAskDrive','AlwaysAskWait','ConfidenceThreshold','HandTunedRule']
sizes = ['small','medium','large']
seeds = m['test_seeds']
assert len(rows)==900 and len(seeds)==len(set(seeds))==50
lookup = {(r['policy'],r['battery'],r['seed']):r for r in rows}
assert len(lookup)==900 and all(r['split']=='test' for r in rows)
for seed in seeds:
    assert len({lookup[p,b,seed]['map_digest'] for p in policies for b in sizes})==1
assert len({lookup[policies[0],sizes[0],s]['map_digest'] for s in seeds})==50
train = list(csv.DictReader((a.train/'summary.csv').open(encoding='utf-8-sig')))
assert len(train)==27
margins=[.05,.15,.25]; thresholds=[.5,.75,1.]
heat=np.array([[np.mean([float(next(r['mean_return'] for r in train if float(r['margin'])==x and float(r['threshold'])==y and r['battery']==b)) for b in sizes]) for y in thresholds] for x in margins])
figdir=a.out/'figures'; tabdir=a.out/'tables'
figdir.mkdir(parents=True,exist_ok=True); tabdir.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
rng=np.random.default_rng(20261127)
idx=rng.integers(0,50,size=(20000,50))
metrics={'success_rate':'success','mean_return':'return','dock_return_rate':'returned_to_dock','mean_energy_wh':'energy_wh','mean_time_s':'time_s','mean_llm_calls':'llm_calls','mean_shield_interventions':'shield_interventions'}
stats=[]
for pol in policies:
    for b in sizes+['all']:
        group=sizes if b=='all' else [b]
        for metric,key in metrics.items():
            values=np.array([[lookup[pol,bat,s][key] for bat in group] for s in seeds],dtype=float).mean(axis=1)
            assert np.isfinite(values).all()
            lo,hi=np.quantile(values[idx].mean(axis=1),[.025,.975])
            stats.append(dict(policy=pol,battery=b,metric=metric,mean=values.mean(),ci_low=lo,ci_high=hi))
with (tabdir/'test_metrics_bootstrap.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(stats[0]));w.writeheader();w.writerows(stats)
def vals(metric,b='all',scale=1):
    r=[next(r for r in stats if r['policy']==pol and r['battery']==b and r['metric']==metric) for pol in policies]
    return tuple(np.array([x[k] for x in r])*scale for k in ['mean','ci_low','ci_high'])
def save(fig,name):
    fig.tight_layout()
    for ext in ['png','svg']: fig.savefig(figdir/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def bar(metric,title,ylabel,name,scale=1):
    fig,ax=plt.subplots(figsize=(9,4.6)); v,l,h=vals(metric,scale=scale)
    ax.bar(labels,v,yerr=[np.maximum(0,v-l),np.maximum(0,h-v)],capsize=4)
    ax.set(title=title,ylabel=ylabel);ax.tick_params(axis='x',rotation=24);ax.grid(axis='y',alpha=.2)
    if scale==100: ax.set_ylim(0,105)
    save(fig,name)
fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(6)
for i,b in enumerate(sizes):
    v,l,h=vals('success_rate',b,100);ax.bar(x+(i-1)*.25,v,.25,label=b.title(),yerr=[np.maximum(0,v-l),np.maximum(0,h-v)],capsize=2)
ax.set(xticks=x,xticklabels=labels,ylabel='Success rate (%)',title='Task Success Rate by Battery Capacity',ylim=(0,108));ax.tick_params(axis='x',rotation=24);ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'01_success_by_battery')
bar('mean_return','Mean Return with 95% Confidence Intervals','Mean return','02_mean_return')
bar('dock_return_rate','Dock Return Rate','Dock return rate (%)','03_dock_return',100)
bar('mean_energy_wh','Mean Energy Consumption','Energy (Wh)','04_energy')
bar('mean_time_s','Mean Mission Duration','Simulated time (s)','05_duration')
fig,axes=plt.subplots(2,1,figsize=(9,7))
for ax,metric,title in zip(axes,['mean_llm_calls','mean_shield_interventions'],['LLM calls per episode','Shield interventions per episode']):
    v,l,h=vals(metric);ax.bar(labels,v,yerr=[np.maximum(0,v-l),np.maximum(0,h-v)],capsize=3);ax.set_ylabel(title);ax.tick_params(axis='x',rotation=24);ax.grid(axis='y',alpha=.2)
fig.suptitle('LLM Calls and Shield Interventions');save(fig,'06_calls_and_shield')
fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(heat,cmap='viridis');fig.colorbar(im,ax=ax,label='Mean return')
ax.set(xticks=range(3),xticklabels=thresholds,yticks=range(3),yticklabels=margins,xlabel='Ambiguity threshold',ylabel='Battery margin',title='Training Parameter Search')
for i in range(3):
    for j in range(3): ax.text(j,i,f'{heat[i,j]:.2f}',ha='center',va='center',color='white' if im.norm(heat[i,j])<.55 else 'black')
ax.add_patch(plt.Rectangle((.5,.5),1,1,fill=False,edgecolor='red',linewidth=2));save(fig,'07_training_search')
print('FIGURES COMPLETE: 7 PNG + 7 SVG')
print('Bootstrap table:',tabdir/'test_metrics_bootstrap.csv')

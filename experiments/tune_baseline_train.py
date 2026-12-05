"""Manual training-only parameter search on a pinned simulator snapshot."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--initial', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
source = a.source.resolve()
sys.path.insert(0, str(source))
import numpy as np
import core.policies.baselines as baselines
from sim2d.env import TDGHEnv
from sim2d.config import Sim2DConfig

assert Path(baselines.__file__).resolve().is_relative_to(source)
info = json.loads((a.initial / 'run-info.json').read_text(encoding='utf-8-sig'))
# run-info.json holds the digest of a Windows checkout (CRLF line endings),
# so hash the file with CRLF endings whatever the checkout has.
digest = hashlib.sha256(
    Path(baselines.__file__).read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest()
assert digest.lower() == info['baseline_sha256'].lower(), 'Baseline version changed'
assert info['simulator_commit'] == 'ced19f4425ff374232bad89e5036fea3e26e5d3d'
assert info['split'] == 'train' and info['base_seed'] == 0
sizes = ['small', 'medium', 'large']
initial = {s: json.loads((a.initial / (s+'.json')).read_text(encoding='utf-8-sig')) for s in sizes}
for s in sizes:
    assert initial[s]['split'] == 'train' and initial[s]['episodes'] == 20
    assert initial[s]['sim'] == initial['small']['sim'], 'Different simulator settings'
cfg = Sim2DConfig.from_dict(initial['small']['sim'])
candidates = [(m,t) for m in (.05,.15,.25) for t in (.5,.75,1.0)]
a.out.mkdir(parents=True, exist_ok=False)
manifest = {
    'simulator_commit': info['simulator_commit'], 'baseline_sha256': digest,
    'source': str(source), 'initial': str(a.initial.resolve()),
    'split': 'train', 'base_seed': 0, 'episode_indices': list(range(20)),
    'candidates': candidates, 'sim': cfg.to_dict(),
    'selection': 'Equal-weight mean return over three battery sizes; ties: higher success, fewer battery deaths, lower energy, candidate order',
    'note': 'Training selection only. No validation/test evaluation. Initial .05/.5 results reused.'
}
(a.out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
summaries = []
map_hashes = {}
with (a.out/'episodes.jsonl').open('w', encoding='utf-8') as log:
    for margin, threshold in candidates:
        for size in sizes:
            print(f'RUN margin={margin} threshold={threshold} battery={size}', flush=True)
            if (margin, threshold) == (.05,.5):
                s = initial[size]['results'][size+'/HandTunedRule']['summary']
                row = dict(margin=margin, threshold=threshold, battery=size,
                           mean_return=s['mean_return'], success_rate=s['success_rate'],
                           battery_deaths=s['outcomes']['battery_dead'],
                           mean_energy_wh=s['mean_energy_wh'], reused=True)
            else:
                records = []
                env = TDGHEnv(cfg, n_actions=4, battery_size=size)
                try:
                    for i in range(20):
                        seed = int(np.random.SeedSequence((0,0,i)).generate_state(1)[0])
                        policy = baselines.HandTunedRule()
                        policy.battery_margin = margin
                        policy.ambiguity_threshold = threshold
                        policy.reset()
                        obs, _ = env.reset(seed=seed)
                        plan_hash = env.plan.digest()
                        assert map_hashes.setdefault(i, plan_hash) == plan_hash, 'Scenario mismatch'
                        total = energy = elapsed = 0.0
                        calls = shields = 0
                        for step in range(1, cfg.max_decisions+2):
                            action = env.actions.index(policy.act(obs))
                            obs, reward, terminated, truncated, details = env.step(action)
                            total += float(reward)
                            energy += float(details.get('energy_wh',0))
                            elapsed += float(details.get('elapsed_s',0))
                            calls += int(details.get('llm_called',False))
                            shields += int(details.get('shield_intervened',False))
                            if terminated or truncated:
                                break
                        else:
                            raise RuntimeError('Decision limit exceeded')
                        outcome = str(details['outcome'])
                        assert np.isfinite([total,energy,elapsed]).all()
                        record = dict(margin=margin, threshold=threshold, battery=size,
                                      episode=i, seed=seed, map_digest=plan_hash, steps=step,
                                      outcome=outcome, cause=env.end_cause,
                                      episode_return=total, energy_wh=energy, time_s=elapsed,
                                      llm_calls=calls, shield_interventions=shields)
                        records.append(record)
                        log.write(json.dumps(record)+'\n')
                        log.flush()
                        if (i+1)%5 == 0:
                            print(f'  {i+1}/20 completed', flush=True)
                finally:
                    env.close()
                row = dict(margin=margin, threshold=threshold, battery=size,
                           mean_return=float(np.mean([r['episode_return'] for r in records])),
                           success_rate=sum(r['outcome']=='success' for r in records)/20,
                           battery_deaths=sum(r['outcome']=='battery_dead' for r in records),
                           mean_energy_wh=float(np.mean([r['energy_wh'] for r in records])), reused=False)
            summaries.append(row)
            print('DONE:', row, flush=True)
            with (a.out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f, fieldnames=list(row)); w.writeheader(); w.writerows(summaries)

ranked=[]
for margin,threshold in candidates:
    group=[r for r in summaries if r['margin']==margin and r['threshold']==threshold]
    ranked.append(dict(margin=margin,threshold=threshold,
                       mean_return=float(np.mean([r['mean_return'] for r in group])),
                       success_rate=float(np.mean([r['success_rate'] for r in group])),
                       battery_deaths=sum(r['battery_deaths'] for r in group),
                       mean_energy_wh=float(np.mean([r['mean_energy_wh'] for r in group]))))
ranked.sort(key=lambda r:(-r['mean_return'],-r['success_rate'],r['battery_deaths'],r['mean_energy_wh']))
(a.out/'selection.json').write_text(json.dumps({'ranking':ranked,'selected':ranked[0],
    'status':'training-selected candidate; independent evaluation pending'},indent=2),encoding='utf-8')
print('TRAINING SEARCH COMPLETE', flush=True)
print(json.dumps(ranked[0],indent=2), flush=True)
print('RESULTS:', a.out.resolve(), flush=True)

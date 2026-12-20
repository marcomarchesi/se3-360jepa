"""Paired, scene-aware analysis for the unscreened ViT rerun. Usage: python analyze_unscreened.py RUN_DIRECTORY"""
from pathlib import Path
import json
import sys
import numpy as np

METHODS = ['dense_photometric_sfm','dense_se3_conv3x3']

def analyze(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    names=manifest['test']
    assert len(set(names))==len(names)==16 and len(set(manifest['train']))==18
    assert not set(map(lambda x:Path(x).stem,names)) & {Path(x).stem for x in manifest['train']}
    rows=[]
    for method in METHODS:
        runs=[]
        for seed in range(3):
            run=json.loads((folder/f'{method}_{seed}.json').read_text())
            assert run['method']==method and run['seed']==seed
            s=run['metrics']
            assert set(s['scenes'])==set(names)
            assert sum(x['n'] for x in s['scenes'].values())==s['pooled']['n']
            assert np.isclose(s['macro'],np.mean([x['r2'] for x in s['scenes'].values()]))
            runs.append([s['pooled']]+[s['scenes'][z] for z in names])
        rows.append(runs)
    def values(metric):
        mat=np.array([[[r[metric] for r in run] for run in m] for m in rows])
        assert np.isfinite(mat).all()
        return mat
    n=values('n')
    assert (n==n[0,0]).all() and (n>0).all()
    report={'test':names,'methods':METHODS,'pixels':int(n[0,0,0]),'seeds':[0,1,2]}
    for metric in ('r2','mae','delta1'):
        x=values(metric)
        pooled=x[:,:,0]
        scene=x[:,:,1:]
        diff=(scene[1]-scene[0]).mean(axis=0)
        # Resample scenes in pairs. Conditional on the three fits per model.
        indices=np.random.default_rng(20261220).integers(0,len(names),(20000,len(names)))
        boot=diff[indices].mean(axis=1)
        report[metric]=dict(pooled_by_seed=pooled.tolist(),pooled_mean=pooled.mean(axis=1).tolist(),
            pooled_std=pooled.std(axis=1).tolist(),pooled_difference=(pooled[1]-pooled[0]).tolist(),
            macro_mean=scene.mean(axis=(1,2)).tolist(),macro_difference=float(diff.mean()),
            macro_difference_scene_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
            leave_one_scene_out_macro_difference_range=[float((diff.sum()-a)/(len(names)-1)) for a in (diff.max(),diff.min())],
            latent_wins=int(np.sum(diff<0 if metric=='mae' else diff>0)),
            scene_means={z:scene[:,:,i].mean(axis=1).tolist() for i,z in enumerate(names)})
    return report

if __name__=='__main__':
    root=Path(sys.argv[1])
    result=analyze(root)
    print(json.dumps(result,indent=2,allow_nan=False))

"""Seal/read checksums and verify mixed-cache coordinate/time invariants."""
from mix.paths import rebase
import argparse
import json
from pathlib import Path
import numpy as np
from utils.io import sha256,write_json
from mix.motion.data import CachedPairs, load_npz
from mix.motion.test_data import check


def seal_cache(root,require_prediction=True):
    root=Path(root);records={};source_records={};manifests={}
    for kind in ('core','omomo'):
        directory=root/kind
        meta=rebase(json.loads((directory/'manifest.json').read_text()))
        manifests[kind]=sha256(directory/'manifest.json')
        if meta['status']!='complete':raise ValueError('Cannot seal incomplete mixed cache')
        if require_prediction:
            prediction=json.loads((directory/'predictions/manifest.json').read_text())
            if prediction['status']!='complete' or prediction['gt_manifest_sha256']!=manifests[kind]:
                raise ValueError('Mixed predictions missing/stale')
            manifests[kind+'_predictions']=sha256(directory/'predictions/manifest.json')
            records[str(Path(rebase(prediction['checkpoint'])).resolve())]=prediction['checkpoint_sha256']
        for split,rows in meta['rows'].items():
            if kind=='core':
                base=meta['base'][split]
                actual=sha256(base['path'])
                if actual!=base['sha256']:raise ValueError('Modified CORE source cache')
                source_records[str(Path(base['path']).resolve())]=actual
            for i,row in enumerate(rows):
                paths=[directory/row['event_file']] if kind=='core' else [directory/row['file'],directory/row['feature_file']]
                if 'body_overlay' in row:paths.append(directory/row['body_overlay'])
                if require_prediction:paths.append(directory/'predictions'/split/f'{i:05d}.npz')
                for p in paths:
                    key=str(p.resolve())
                    if key not in records:records[key]=sha256(p)
                if kind=='omomo':
                    for p in (Path(row['window_file']),Path(row['contact_file'])):
                        key=str(p.resolve())
                        if key not in source_records:source_records[key]=sha256(p)
        print('MIX_CACHE_SEALED',kind,len(records),len(source_records),flush=True)
    result=dict(status='complete',manifests=manifests,files=records,sources=source_records,
        source_files_verified=True,requires_prediction=require_prediction)
    write_json(root/'integrity.json',result)
    return result


def verify_integrity(root,full=True):
    root=Path(root);record=rebase(json.loads((root/'integrity.json').read_text()))
    if record['status']!='complete' or not record['requires_prediction']:raise ValueError('No complete mixed Pred integrity seal')
    for name,expected in record['manifests'].items():
        if name.endswith('_predictions'):path=root/name.replace('_predictions','')/'predictions/manifest.json'
        else:path=root/name/'manifest.json'
        if sha256(path)!=expected:raise ValueError('Mixed cache manifest changed after seal')
    if full:
        for path,expected in {**record['files'],**record['sources']}.items():
            if sha256(path)!=expected:raise ValueError('Mixed cache file changed: '+path)
    return record


def coordinate_probe(root):
    """Check rotations and source palm nearest-point distance, plus CORE window offsets."""
    records=[]
    for kind in ('core','omomo'):
        for split in ('train','calibration'):
            cache=CachedPairs(Path(root)/kind,split,require_prediction=True)
            for i in sorted(set([0,min(1,len(cache)-1),len(cache)-1])):
                row=cache.rows[i];pair=cache[i]
                if kind=='core':
                    from mix.motion.data import CORE_DATA
                    source=load_npz(CORE_DATA/'sequences'/f'{row["source_id"]}.npz')
                    start=row.get('ground_window_start',row.get('planner_start',0));n=len(pair[0]['frame_valid'])
                    np.testing.assert_allclose(pair[0]['obj_pose'].numpy(),source['obj_pose'][start:start+n],atol=1e-6)
                    trajectory_error=float(np.abs(pair[0]['obj_pose'].numpy()-source['obj_pose'][start:start+n]).max())
                    records.append(dict(dataset=kind,split=split,index=i,source_start=start,trajectory_max_error=trajectory_error))
                else:
                    source=load_npz(row['contact_file']);ids=np.arange(0,row['source_end']-row['source_start'],2)
                    actual=np.linalg.norm(source['palm_positions'][ids]-source['points'][ids],axis=-1)
                    error=float(np.max(np.abs(actual-source['distances'][ids])))
                    if error>2e-5:raise ValueError('OMOMO contact metric conversion mismatch')
                    p=pair[0];active=p['contact_valid'].numpy()[:,0]>.5
                    # Accepted old pseudo wrists alter palms; record separately, never mistake them for raw measured hands.
                    palm=p['native_joints'].numpy()[:,[28,43]]
                    distance=np.linalg.norm(palm-p['contact_points'].numpy()[:,0],axis=-1)
                    records.append(dict(dataset=kind,split=split,index=i,source_metric_max_error_m=error,
                        cached_pseudo_palm_contact_mean_m=float(distance[active].mean()) if active.any() else None,
                        pseudo_finger_supervision=True))
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    if a.verify_only:
        result=verify_integrity(a.cache);print('MIX_CACHE_INTEGRITY_VERIFIED',len(result['files']))
    else:
        result=dict(invariants=check(a.cache),coordinate_probes=coordinate_probe(a.cache))
        sealed=seal_cache(a.cache);result['integrity']=dict(files=len(sealed['files']),sources=len(sealed['sources']))
        if a.output:write_json(a.output,result)
        print('MIX_CACHE_AUDIT_COMPLETE',result['integrity'])

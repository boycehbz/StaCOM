"""Compact mixed-motion cache, reusing the existing immutable body/geometry caches.

Preparation stores OMOMO at physical 15 Hz and recomputes 10 cm labels and
sparse-foot events. A separate refresh stage, after mixed touch training, writes
new Pred conditions for BOTH datasets. No previous contact predictions survive.
"""
from mix.cache_identity import cache_source_digest
from mix.paths import DATA_FOLDER, rebase, training_cache
import argparse
from collections import OrderedDict
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from utils.io import sha256, write_json, atomic_npz
from mix.motion.data_sources import ROOT, OMOMO, SINGLE_CACHE, ensure_omomo_index

VERSION = 'mixed_cached_physical15_contact10_v1'
CORE = DATA_FOLDER/'motion/core4d/ground_windows'
CORE_DATA = DATA_FOLDER/'smplx/core4d/contacts_10cm'
FINE = DATA_FOLDER/'motion/omomo/collision_geometry'
DEFAULT = training_cache('motion')
EVENTS = ('count','first','start','peak','end','landing','height','censored','travel','side')


def sparse_targets(data):
    """Same representable event schema, with velocity thresholds evaluated at15Hz."""
    from mix.motion.pair.sparse_labels import extract
    from mix.motion.gait.event_book import MAX_EVENTS
    j = np.asarray(data['native_joints'])
    feet = j[:,60:66].reshape(len(j),2,3,3).mean(2)
    events, _ = extract(feet, np.asarray(data['gt_sole_height']), fps=15.)
    out = {k: np.zeros(MAX_EVENTS,np.float32) for k in ('start','peak','end','height')}
    root = j[:,0][:,[0,2]]
    out.update(count=np.asarray(len(events),np.int64), first=np.asarray(events[0]['side'] if events else 0,np.int64),
        side=np.zeros(MAX_EVENTS,np.int64), landing=np.zeros((MAX_EVENTS,2),np.float32),
        censored=np.zeros((MAX_EVENTS,2),np.float32),
        travel=np.asarray(np.linalg.norm(np.diff(root,axis=0),axis=-1).sum(),np.float32))
    for i,e in enumerate(events):
        for k in ('start','peak','end','height','side'): out[k][i]=e[k]
        out['censored'][i]=e['censored']
    return {'event_target_'+k:v for k,v in out.items()} | {
        'event_cache_hit':np.asarray(True), 'event_target_repaired':np.asarray(False)}


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def _geometry_feature(mesh_path, directory):
    key=sha256(mesh_path)[:24]
    path=directory/'features'/f'{key}.npz'
    if not path.exists():
        import trimesh
        from mix.touch.conditioning import build_fixed_condition
        mesh=trimesh.load(mesh_path,force='mesh',process=False)
        state=np.random.get_state()
        try: values=build_fixed_condition(mesh,np.eye(4,dtype=np.float32)[None],seed=42)
        finally: np.random.set_state(state)
        atomic_npz(path,points=values['obj_points'][0],bps=values['obj_bps'][0])
    return key


def _omomo_sample(row):
    old=load_npz(row['window_file'])
    real=int(old['frame_valid'].sum()); ids=np.arange(0,real,2)
    # The cached frame transform is already fixed world-horizontal, matching CORE.
    values={k:(v[ids].copy() if v.ndim and v.shape[0]==len(old['frame_valid']) else v.copy())
            for k,v in old.items() if k not in ('seq_idx','window_start','valid')}
    contact=load_npz(row['contact_file'])
    valid=(contact['distances'][ids]<=.10).astype(np.float32)
    frame=values['motion_frame']; origin=frame[:,:3,3]
    # No frame rotation in either fixed cache. Fail instead of applying an invalid translation.
    if not np.allclose(frame[:,:3,:3],np.eye(3),atol=1e-6):
        raise ValueError('Unexpected rotated OMOMO motion frame')
    values['contact_points']=(contact['points'][ids]-origin[:,None,None])*valid[...,None]
    values['contact_normals']=contact['normals'][ids]*valid[...,None]
    values['contact_valid']=valid
    values['gt_palm_surface_error_m']=contact['distances'][ids,0]
    values['wrist_label_valid']=np.ones((len(ids),2),np.float32)
    # Grasp is geometry pseudo supervision; never invent measured fingers.
    values['grasp_valid']*=valid[:,0]
    local=np.einsum('tji,tahj->tahi',values['obj_pose'][:,:3,:3],
        contact['points'][ids]-values['obj_pose'][:,None,None,:3,3])
    hold=valid[:,0].copy()
    if len(ids)>1: hold[1:]*=(np.linalg.norm(np.diff(local[:,0],axis=0),axis=-1)<.03)
    values['hold_valid']=hold
    j=values['native_joints']
    values['root_pelvis_world']=j[:,0]+origin
    values['arm_chain_length_m']=np.linalg.norm(j[:,[16,17]]-j[:,[18,19]],axis=-1)+np.linalg.norm(j[:,[18,19]]-j[:,[20,21]],axis=-1)
    values['leg_chain_length_m']=np.linalg.norm(j[:,[1,2]]-j[:,[4,5]],axis=-1)+np.linalg.norm(j[:,[4,5]]-j[:,[7,8]],axis=-1)
    values.update(sparse_targets(values))
    if not all(np.isfinite(v).all() for v in values.values()): raise ValueError('Nonfinite OMOMO cache')
    return values,ids


def prepare(output=DEFAULT,limit=0):
    """CPU only. The small limit is an explicitly marked implementation probe."""
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    identity=dict(version=VERSION,limit=int(limit),fps=15.,code_sha256=cache_source_digest(Path(__file__)),
        source_index_code_sha256=cache_source_digest(Path(__file__).with_name('data_sources.py')),
        omomo_cache_manifest_sha256=sha256(SINGLE_CACHE/'manifest.json'),
        core_manifests={s:sha256(CORE/(s+'.json')) for s in ('train','calibration')})
    for dataset in ('core','omomo'):
        directory=output/dataset;directory.mkdir(exist_ok=True)
        marker=directory/'manifest.json'
        if marker.exists():
            old=json.loads(marker.read_text())
            if old['identity']!=identity: raise ValueError('Mix cache changed; use a new directory')
            if old['status']=='complete': continue
        rows_by_split={};base={}; features={}
        if dataset=='core':
            for split in ('train','calibration'):
                meta=json.loads((CORE/(split+'.json')).read_text())
                base[split]=dict(path=str(CORE/(split+'.pt')),sha256=meta['sha256'])
                saved=torch.load(str(CORE/(split+'.pt')),map_location='cpu',weights_only=False,mmap=True)
                rows=[]
                for i,(pair,row) in enumerate(zip(saved['pairs'],saved['rows'])):
                    if limit and i>=limit:break
                    eventfile=f'events/{split}/{i:05d}.npz'
                    if not (directory/eventfile).exists():
                        values={}
                        for actor in range(2):
                            for k,v in sparse_targets({k:v.numpy() for k,v in pair[actor].items() if torch.is_tensor(v)}).items():
                                values[f'{actor}_{k}']=v
                        atomic_npz(directory/eventfile,**values)
                    rows.append(dict(rebase(row),index=i,dataset='core',source_fps=15.,fps=15.,stride=1,event_file=eventfile))
                rows_by_split[split]=rows
                del saved
        else:
            index=ensure_omomo_index()
            fine=rebase(json.loads((FINE/'manifest.json').read_text()))
            for split in ('train','calibration'):
                selected=[r for r in index['rows'] if r['split']==split]
                if limit:selected=selected[:limit]
                rows=[]
                for ordinal,row in enumerate(selected):
                    mesh=row['mesh']; coarse=SINGLE_CACHE/'object_geometry'/(hashlib.sha256(row['obj_path'].encode()).hexdigest()[:24]+'.npz')
                    if mesh not in fine['objects'] or not coarse.exists():
                        raise FileNotFoundError('OMOMO geometry cache missing: '+mesh)
                    if mesh not in features: features[mesh]=_geometry_feature(mesh,directory)
                    filename=f'windows/{split}/{row["index"]:05d}.npz'
                    target=directory/filename
                    if not target.exists():
                        values,ids=_omomo_sample(row);atomic_npz(target,**values)
                    else:
                        ids=np.arange(0,row['frames'],2)
                    rows.append(dict(row,dataset='omomo',file=filename,object_key=features[mesh],
                        source_fps=30.,fps=15.,stride=2,source_frame_indices=(ids+row['source_start']).tolist(),
                        coarse_geometry=str(coarse),fine_geometry=fine['objects'][mesh],
                        feature_file=f'features/{features[mesh]}.npz',frames=len(ids)))
                    if ordinal%500==0:print('MIX_GT_CACHE',split,ordinal+1,len(selected),flush=True)
                rows_by_split[split]=rows
            base=dict(fine_geometry_root=str(FINE/'normalized_geometry'),source_index=str(output/'omomo_source_index.json'))
        groups={s:{r['source_id'] for r in rows} for s,rows in rows_by_split.items()}
        if groups['train']&groups['calibration']:raise ValueError('Source group split leakage')
        write_json(marker,dict(status='complete',identity=identity,dataset=dataset,
            rows=rows_by_split,base=base,contact_threshold_m=.10,physical_fps=15.,
            official_test_used=False,old_pred_conditions_reused=False,
            sparse_event_policy='same representation and thresholds; physical speed evaluated at15Hz',
            actor_policy='CORE both; OMOMO one present actor alternates each exposure'))
    return output


class CachedPairs(Sequence):
    def __init__(self,directory,split,require_prediction=True):
        self.directory=Path(directory);self.split=split
        self.manifest=rebase(json.loads((self.directory/'manifest.json').read_text()))
        if self.manifest['status']!='complete':raise ValueError('Incomplete mixed GT cache')
        self.rows=self.manifest['rows'][split];self.kind=self.manifest['dataset']
        self.base=None;self.grids=OrderedDict();self.feature_cache={};self.body_overlays=OrderedDict()
        if self.kind=='core':
            self.base=torch.load(self.manifest['base'][split]['path'],map_location='cpu',weights_only=False,mmap=True)
        self.require_prediction=require_prediction
        marker=self.directory/'predictions/manifest.json'
        self.pred=json.loads(marker.read_text()) if marker.exists() else None
        if require_prediction and (not self.pred or self.pred['status']!='complete'):
            raise ValueError('Fresh MIX touch predictions must finish before motion training')
        if require_prediction and self.pred['gt_manifest_sha256']!=sha256(self.directory/'manifest.json'):
            raise ValueError('Pred cache references different mixed GT')

    def __len__(self):return len(self.rows)

    def core_body_pair(self, index, fields=None):
        """Teacher data with optional versioned body repair, also used by AMP.

        Original base tensors are never mutated. Full-sequence overlays are
        sliced on the original window boundaries; geometry caches stay shared.
        """
        row = self.rows[index]
        pair = [{k:rebase(v) if isinstance(v,str) else v for k,v in p.items() if fields is None or k in fields}
                for p in self.base['pairs'][row['index']]]
        if 'body_overlay' in row:
            name = row['body_overlay']
            if name not in self.body_overlays:
                self.body_overlays[name] = load_npz(self.directory/name)
                if len(self.body_overlays) > 8:
                    self.body_overlays.popitem(last=False)
            self.body_overlays.move_to_end(name)
            values = self.body_overlays[name]
            start, end = row['body_overlay_start'], row['body_overlay_end']
            for actor, p in enumerate(pair):
                for key in self.manifest['body_overlay_fields']:
                    if fields is None or key in fields:
                        v = values[key][actor, start:end]
                        if v.shape != p[key].shape:
                            raise ValueError('Body overlay shape mismatch: '+key)
                        p[key] = torch.from_numpy(v.copy())
        return pair

    def _geometry(self,row):
        key=row['object_key']
        if key not in self.grids:
            values={k:torch.from_numpy(v) for k,v in load_npz(row['coarse_geometry']).items()}
            entry=row['fine_geometry']; p=Path(self.manifest['base']['fine_geometry_root'])/(entry['key']+'.npz')
            fine=load_npz(p)
            values.update(training_body_collision_grid=torch.from_numpy(fine['grid']),
                training_body_collision_lo=torch.from_numpy(fine['lo']*entry['scale']),
                training_body_collision_hi=torch.from_numpy(fine['hi']*entry['scale']),
                training_body_collision_scale=torch.tensor(entry['scale'],dtype=torch.float32),
                training_body_collision_watertight=torch.tensor(entry['watertight']))
            self.grids[key]=values
            if len(self.grids)>8:self.grids.popitem(last=False)
        self.grids.move_to_end(key)
        return self.grids[key]

    def __getitem__(self,index):
        if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
        row=self.rows[index]
        if self.kind=='core':
            pair=self.core_body_pair(index)
            events=load_npz(self.directory/row['event_file'])
            for actor,p in enumerate(pair):
                for k in list(p):
                    if k.startswith('conditioning_contact_'):del p[k]
                p.update({k[2:]:torch.from_numpy(v) for k,v in events.items() if k.startswith(f'{actor}_')})
        else:
            p={k:torch.from_numpy(v) for k,v in load_npz(self.directory/row['file']).items()}
            key=row['object_key']
            if key not in self.feature_cache:self.feature_cache[key]=load_npz(self.directory/row['feature_file'])
            feat=self.feature_cache[key];obj=p['obj_pose'].numpy();local=feat['points']
            points=np.concatenate((np.einsum('tij,nj->tni',obj[:,:3,:3],local[:,:3])+obj[:,None,:3,3],
                                   np.einsum('tij,nj->tni',obj[:,:3,:3],local[:,3:])),axis=-1)
            p['obj_points']=torch.from_numpy(points.astype(np.float32))
            p['obj_bps']=torch.from_numpy(np.broadcast_to(feat['bps'],(len(obj),1024)).copy())
            p.update(self._geometry(row));p['object_mesh_path']=row['mesh']
            pair=[dict(p),dict(p)]
        if self.require_prediction:
            pred=load_npz(self.directory/'predictions'/self.split/f'{index:05d}.npz')
            for actor in range(2):pair[actor].update({k:torch.from_numpy(v[actor]) for k,v in pred.items()})
        else:
            for p in pair:
                for k in ('points','normals','valid'):p['conditioning_contact_'+k]=p['contact_'+k]
        return pair


def load_cache(directory,split,require_prediction=True):
    pairs=CachedPairs(directory,split,require_prediction)
    return dict(pairs=pairs,rows=pairs.rows,contact_sha256=pairs.pred['checkpoint_sha256'] if pairs.pred else None,
        physical_fps=15.,dataset=pairs.kind,manifest=pairs.manifest),sha256(Path(directory)/'manifest.json')


def _prediction_arrays(model,pair,mesh_path,device,swap=False):
    from mix.touch.predict import infer
    from scipy.spatial import cKDTree
    import trimesh
    condition={k:pair[0][k].numpy() for k in ('obj_pose','obj_points','obj_bps')}
    result=infer(model,condition,device)
    points=result['points_unmasked'];valid=result['valid']
    if swap:points=points[:,::-1].copy();valid=valid[:,::-1].copy()
    obj=condition['obj_pose'];mesh=trimesh.load(mesh_path,force='mesh',process=False)
    local=np.einsum('tji,tphj->tphi',obj[:,:3,:3],points-obj[:,None,None,:3,3])
    nearest=cKDTree(mesh.vertices).query(local.reshape(-1,3))[1]
    normal=np.asarray(mesh.vertex_normals)[nearest].reshape(local.shape)
    normal=np.einsum('tij,tphj->tphi',obj[:,:3,:3],normal).astype(np.float32)
    return points,normal,valid


def refresh(output,checkpoint,device='cuda:0'):
    from model.contact import load_checkpoint
    from mix.motion.slot_assignment import person_assignment
    output=Path(output);checkpoint=Path(checkpoint);model,saved=load_checkpoint(checkpoint,device)
    checkpoint_hash=sha256(checkpoint)
    for kind in ('core','omomo'):
        directory=output/kind;marker=directory/'predictions/manifest.json'
        identity=dict(checkpoint_sha256=checkpoint_hash,gt_manifest_sha256=sha256(directory/'manifest.json'),
            code_sha256=cache_source_digest(Path(__file__)))
        if marker.exists():
            previous=json.loads(marker.read_text())
            if any(previous[k]!=v for k,v in identity.items()):raise ValueError('Fresh touch checkpoint changed; use new cache output')
            if previous['status']=='complete':continue
        write_json(marker,dict(status='preparing',**identity,checkpoint=str(checkpoint.resolve())))
        counts={}
        for split in ('train','calibration'):
            cache=CachedPairs(directory,split,require_prediction=False)
            # CORE IDs are permuted once per complete source sequence, including all windows.
            core_predictions={}
            for i,row in enumerate(cache.rows):
                target=directory/'predictions'/split/f'{i:05d}.npz'
                if target.exists():continue
                pair=cache[i]
                if kind=='core':
                    sid=row['source_id']
                    if sid not in core_predictions:
                        arrays=load_npz(CORE_DATA/'sequences'/f'{sid}.npz')
                        import trimesh
                        from mix.touch.conditioning import build_fixed_condition
                        from mix.touch.predict import infer
                        mesh=trimesh.load(row['mesh'],force='mesh',process=False)
                        condition=build_fixed_condition(mesh,arrays['obj_pose'],seed=42)
                        result=infer(model,condition,device)
                        swap,_=person_assignment(result['points_unmasked'],result['valid'],arrays['contact_points'],arrays['contact_valid'])
                        full=[{k:torch.from_numpy(v) for k,v in condition.items()}]*2
                        # Reuse the already inferred result; only normals need nearest lookup.
                        points=result['points_unmasked'];valid=result['valid']
                        if swap:points=points[:,::-1].copy();valid=valid[:,::-1].copy()
                        from scipy.spatial import cKDTree
                        obj=arrays['obj_pose'];local=np.einsum('tji,tphj->tphi',obj[:,:3,:3],points-obj[:,None,None,:3,3])
                        ids=cKDTree(mesh.vertices).query(local.reshape(-1,3))[1]
                        normals=np.einsum('tij,tphj->tphi',obj[:,:3,:3],np.asarray(mesh.vertex_normals)[ids].reshape(local.shape)).astype(np.float32)
                        core_predictions[sid]=(points,normals,valid)
                    start=row.get('ground_window_start',row.get('planner_start',0));n=len(pair[0]['frame_valid'])
                    points,normals,valid=(v[start:start+n] for v in core_predictions[sid])
                else:
                    points,normals,valid=_prediction_arrays(model,pair,row['mesh'],device)
                origin=pair[0]['motion_frame'][:,:3,3].numpy()
                values=dict(conditioning_contact_points=np.moveaxis((points-origin[:,None,None])*valid[...,None],1,0)[:,:,None].copy(),
                    conditioning_contact_normals=np.moveaxis(normals*valid[...,None],1,0)[:,:,None].copy(),
                    conditioning_contact_valid=np.moveaxis(valid,1,0)[:,:,None].copy())
                atomic_npz(target,**values)
                if i%100==0:print('MIX_PRED_CACHE',kind,split,i+1,len(cache),flush=True)
            counts[split]=len(cache)
        write_json(marker,dict(status='complete',**identity,checkpoint=str(checkpoint.resolve()),epoch=saved.get('epoch'),
            counts=counts,old_contact_predictions_reused=False,core_assignment='one permutation per full sequence',
            omomo_assignment='slot-specific predictions; alternate supervised slot without GT-based slot picking'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--contact-checkpoint',type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--refresh-only',action='store_true')
    args=parser.parse_args();torch.set_num_threads(2)
    if not args.refresh_only:prepare(args.output,args.limit)
    if args.contact_checkpoint:refresh(args.output,args.contact_checkpoint,args.device)


if __name__=='__main__':main()

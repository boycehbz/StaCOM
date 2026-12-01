"""Rebuild repaired contacts at 10cm and audit the metric geometry contract.

Reuses only hash-verified body decoding from v1; recomputes nearest vertices.
Writes a separate data version. No automatic floor fitting or body displacement.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil

import joblib
import numpy as np

from mix.paths import DATA_FOLDER
from utils.io import ROOT, DATA, SLOTS, atomic_npz, now, sha256, write_json
from preprocessing.core4d.surface_labels import get_mesh_data
from preprocessing.omomo.compute_contacts import nearest_surface, cache_name

VERSION = 'core4d_repaired_contact10_metric_v2'
OUTPUT = DATA_FOLDER / 'smplx/core4d' / 'contacts_10cm'
REPORT = ROOT / 'output/qualityReport/motion/double' / 'contacts_10cm'
THRESHOLD_M = .10


def summary(values):
    a = np.asarray(values).reshape(-1)
    return dict(min=float(a.min()), p05=float(np.quantile(a,.05)),
                median=float(np.median(a)), p95=float(np.quantile(a,.95)), max=float(a.max()))


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError(f'Source hash mismatch: {path}')


def prepare(source=DATA, output=OUTPUT, report=REPORT):
    source, output, report = map(lambda p: Path(p).resolve(), (source, output, report))
    if output == source or source in output.parents or output in source.parents:
        raise ValueError('Use an independent sibling data version')
    # Only resume a partial build made from the same sealed source.
    identity = dict(source_sha256=sha256(source/'conversion_manifest.json'), version=VERSION)
    marker = output/'preparation_identity.json'
    if output.exists() and not (marker.is_file() and json.loads(marker.read_text()) == identity):
        raise FileExistsError(f'Output already exists; preserve it: {output}')
    if all((output/name).is_file() for name in ('conversion_manifest.json', 'contacts/cache_manifest.json', 'status.json')):
        if json.loads((output/'status.json').read_text()).get('status') == 'complete':
            return
    original = json.loads((source/'conversion_manifest.json').read_text())
    if original['status'] != 'complete' or original['slot_order'] != SLOTS:
        raise ValueError('Require complete paired repaired body data')
    repaired = DATA_FOLDER / 'Core4D_repaired'
    if 'repaired_files_sha256' in original:
        for name, digest in original['repaired_files_sha256'].items():
            checked(repaired/name, digest)
        for name, digest in original['selected_hands_sha256'].items():
            checked(repaired/'official_hands_refined'/(name+'.npz'), digest)
        metadata_path = repaired/'train_metadata.json'
        if not metadata_path.is_file():
            metadata_path = DATA_FOLDER/'CORE4D_real/annot/train_metadata.json'
        checked(metadata_path, original['sequence_metadata_sha256'])
    else:
        checked(DATA_FOLDER/'Core4D_repaired.zip', original['archive_sha256'])
        checked(Path(original['source_annotation']), original['source_annotation_sha256'])
        checked(repaired/'real_repaire_stastic.xlsx', original['acceptance_sheet_sha256'])
    checked(DATA_FOLDER / 'SMPLX_NEUTRAL.pkl', original['body_model_sha256']['SMPLX_NEUTRAL'])
    body_info = original.get('body_transfer_version', '')
    if body_info != 'repaired_native_smplx_official_hands_v1':
        raise ValueError('Unexpected body/hand decoding contract')
    output.mkdir(parents=True, exist_ok=True)
    write_json(marker, identity)
    write_json(output/'status.json', dict(status='preparing', time=now()))
    mesh_cache, mesh_dims = {}, {}
    for relative, record in original['meshes'].items():
        checked(source/relative, record['sha256'])
        target=output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source/relative,target)
        _, mesh = get_mesh_data(output,relative,mesh_cache)
        mesh_dims[relative] = np.ptp(mesh['vertices'],axis=0).tolist()
    objects = {}
    annotations = {}
    for split, digest in original['annotation_sha256'].items():
        checked(source/f'annot/{split}.pkl', digest)
        annotations[split]=joblib.load(source/f'annot/{split}.pkl')
        for sequence in annotations[split]:
            key=sequence['meta']['source_id']
            value=sequence['meta']['obj_path']
            if key in objects and objects[key] != value:
                raise ValueError('Inconsistent object identity')
            objects[key]=value
        (output/'annot').mkdir(exist_ok=True)
        shutil.copy2(source/f'annot/{split}.pkl',output/f'annot/{split}.pkl')
    records, audits = [], []
    split_totals = {s:dict(hand_frames=0, valid5cm=0, valid10cm=0) for s in annotations}
    for record in original['records']:
        name=record['source_id']
        path=source/'sequences'/(name+'.npz')
        checked(path,record['sequence_cache_sha256'])
        with np.load(path) as z:
            a={k:z[k].copy() for k in z.files}
        if not all(np.isfinite(v).all() for v in a.values()):
            raise ValueError('Nonfinite source: '+name)
        j=a['native_joints']; palms=j[:,:,[28,43]]
        _,mesh=get_mesh_data(output,objects[name],mesh_cache)
        distance,indices,points,normals=nearest_surface(palms.reshape(-1,4,3),a['obj_pose'],mesh)
        distance=distance.reshape(-1,2,2)
        error=float(np.abs(distance-a['contact_distances']).max())
        if error>2e-5:
            raise ValueError(f'Decoded body/object metric mismatch: {name} {error}')
        a.update(contact_points=points.reshape(-1,2,2,3),contact_normals=normals.reshape(-1,2,2,3),
                 contact_distances=distance,contact_valid=(distance<=THRESHOLD_M).astype(np.float32),
                 contact_vertex_indices=indices.reshape(-1,2,2))
        # Native pelvis is distinct from the SMPL-X transl parameter. Store both
        # meanings explicitly so later root and sparse-step supervision agree.
        arm=np.linalg.norm(j[:,:,[16,17]]-j[:,:,[18,19]],axis=-1)+np.linalg.norm(j[:,:,[18,19]]-j[:,:,[20,21]],axis=-1)
        leg=np.linalg.norm(j[:,:,[1,2]]-j[:,:,[4,5]],axis=-1)+np.linalg.norm(j[:,:,[4,5]]-j[:,:,[7,8]],axis=-1)
        if not ((arm>.2)&(arm<1.5)).all() or not ((leg>.3)&(leg<1.8)).all():
            raise ValueError('Body lengths inconsistent with metric units: '+name)
        a.update(root_pelvis_world=j[:,:,0].copy(),arm_chain_length_m=arm,leg_chain_length_m=leg)
        atomic_npz(output/'sequences'/(name+'.npz'),**a)
        counts=split_totals[record['split']]
        counts['hand_frames']+=distance.size
        counts['valid5cm']+=int((distance<=.05).sum())
        counts['valid10cm']+=int(a['contact_valid'].sum())
        row=dict(record,sequence_cache_sha256=sha256(output/'sequences'/(name+'.npz')),
                 valid_rate=a['contact_valid'].mean((0,1)).tolist())
        records.append(row)
        audits.append(dict(source_id=name,split=record['split'],frames=len(j),
            recomputed_contact_distance_max_error_m=error,
            arm_chain_m=summary(arm),leg_chain_m=summary(leg),
            pelvis_minus_trans_m=summary(np.linalg.norm(j[:,:,0]-a['trans'],axis=-1)),
            sole_world_y_m=summary(a['gt_sole_height']),
            sole_below_nominal_zero_1cm_person_frame_rate=float((a['gt_sole_height'].min(-1)<-.01).mean()),
            sole_low_quantile_per_person_m=np.quantile(a['gt_sole_height'].min(-1),.05,axis=0).tolist(),
            beta_temporal_range_max=float(np.ptp(a['betas'],axis=0).max())))
    window_hashes={}
    for split, windows in annotations.items():
        current, arrays=None,None
        for i, sequence in enumerate(windows):
            meta=sequence['meta']
            if current!=meta['source_id']:
                current=meta['source_id']
                with np.load(output/'sequences'/(current+'.npz')) as z:
                    arrays={k:z[k].copy() for k in z.files}
            start,end=meta['source_start'],meta['source_end']
            relative=Path('contacts')/split/'contacts_10cm'/cache_name(i,sequence)
            atomic_npz(output/relative,points=arrays['contact_points'][start:end],
                normals=arrays['contact_normals'][start:end],valid=arrays['contact_valid'][start:end],
                distances=arrays['contact_distances'][start:end],
                indices=arrays['contact_vertex_indices'][start:end],
                threshold_m=np.asarray(THRESHOLD_M),slot_order=np.asarray(SLOTS),
                seq_name=np.asarray(meta['seq_name']),source_start=np.asarray(start))
            window_hashes[str(relative)]=sha256(output/relative)
        # Existing contact loader has a fixed legacy path. Canonical files and
        # manifests say 10cm; compatibility link cannot masquerade as 5cm labels.
        link = output/'contacts'/split/'contacts_5cm'
        if not link.is_symlink() or link.readlink() != Path('contacts_10cm'):
            link.symlink_to('contacts_10cm', target_is_directory=True)
    contract=dict(length_unit='metre',world_up_axis='Y',world_horizontal_axes=['X','Z'],
        world_transform_applied=np.eye(4).tolist(),scale_applied=1.,
        root_definition='native_smplx_joint_0_pelvis_world_not_transl',
        arm_chain_definition='shoulder16/17-elbow18/19-wrist20/21; no fixed palm extension included',
        leg_chain_definition='hip1/2-knee4/5-ankle7/8',
        contact_threshold_m=THRESHOLD_M,contact_reference='native palms28/43 to nearest object vertex',
        fps=original['fps'],fps_source=original['fps_source'],
        ground=dict(status='unresolved_source_calibration',nominal_world_y_m=0.,
                    policy='Preserve source geometry. Sole quantiles are diagnostics, not a fitted ground plane.'),
        gate=dict(contact_geometry_verified=True,motion_ground_calibration_verified=False),
        immutable_source_manifest_sha256=sha256(source/'conversion_manifest.json'))
    write_json(output/'metric_contract.json',contract)
    manifest=copy.deepcopy(original)
    manifest.update(format_version=VERSION,threshold_m=THRESHOLD_M,records=records,created_at=now(),
        script_sha256=sha256(Path(__file__)),source_body_data=str(source),
        source_body_manifest_sha256=sha256(source/'conversion_manifest.json'),
        metric_contract_sha256=sha256(output/'metric_contract.json'),
        preparation_policy='Hash-verified immutable body decoding; freshly recomputed nearest-vertex contacts',
        motion_training_ready=False)
    write_json(output/'conversion_manifest.json',manifest)
    write_json(output/'contacts/cache_manifest.json',dict(status='complete',threshold_m=THRESHOLD_M,
        processing_version='repaired_official_hands_raw_10cm_metric_v2',slot_order=SLOTS,
        conversion_manifest_sha256=sha256(output/'conversion_manifest.json'),
        canonical_subdirectory='contacts_10cm',legacy_loader_symlink='contacts_5cm -> contacts_10cm',
        cache_files_sha256=window_hashes))
    result=dict(status='contact_preprocessing_complete',data=str(output),sequences=len(records),
        split_totals=split_totals,metric_contract=contract,mesh_extents_m=mesh_dims,per_sequence=audits,
        motion_training_ready=False,time=now())
    write_json(report/'metric_audit.json',result)
    write_json(output/'status.json',dict(status='complete',stage='contact_preprocessing',
        sequences=len(records),split_windows=original['split_windows'],motion_training_ready=False,time=now()))
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_sequence','mesh_extents_m','metric_contract')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DATA)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--report',type=Path,default=REPORT)
    args=parser.parse_args()
    prepare(args.source,args.output,args.report)

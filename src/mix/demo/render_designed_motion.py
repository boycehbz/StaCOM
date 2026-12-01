"""Generate and render a MIX two-person sequence from a timed demo and its predicted contacts."""
from mix.demo.metadata import metadata_dir, metadata_file
from mix.demo.outputs import MOTION_VIDEO
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import trimesh

from mix.demo.render_smooth_touch import HZ, SIZE, encoder, render_mode
from mix.demo import runtime as p
from mix.demo.runtime import decode, export, check_export, check_motion, checked_trace
from utils.io import ROOT, sha256, write_json
from utils.video import verify_video


BASELINE_MOTION = ROOT / 'output/mix_result/motion/baseline/epoch_029.pkl'


@torch.no_grad()
def sample_sequence(model, mesh, mesh_path, obj, ct, floor, geometry_dir,
                    *, relax_contact_root_guard=True, physics=False):
    geo = p.geometry_cache(mesh,geometry_dir,64)
    data = p.inputs(mesh,obj,ct,geo,str(mesh_path),floor)
    for k,v in [('object_bottom_v54',(np.einsum('ti,vi->tv',obj[:,1,:3],mesh.vertices)+obj[:,1,3,None]).min(-1)),
                ('foot_object_cloud_v54',p.object_samples(mesh,4096))]:
        data[k]=torch.from_numpy(v.astype(np.float32))[None].expand(2,*v.shape).clone()
    assert not {'pose','trans','betas','joints','native_joints','event_target_start'}.intersection(data)
    data = {k:v.to(model.global_mean.device) if torch.is_tensor(v) else v for k,v in data.items()}
    refiner = None
    if physics:
        from functools import partial
        from mix.physics.refinement import refine
        refiner = partial(refine, model=model, data=data, trajectory=obj, contacts=ct,
                          mesh_path=mesh_path, floor=floor)
    print('SAMPLE',mesh_path.name,len(obj),flush=True)
    with (model.observed_actor(None),
          patch.object(model, 'sampling_adjacent_v62', True),
          patch.object(model, 'contact_root_guard_relaxed', relax_contact_root_guard)):
        x = model.sample(data,steps=50,seed=42,guidance=True,physics_refiner=refiner)
        checked_trace(model.last_guidance_v2, physics=physics)
        arr, contacts = export(model,x,data,dict(obj_pose=obj,ground_height=np.asarray(floor)),ct,None)
        check_motion(arr,obj,ct)
        checks = check_export(x,data,arr)
    return arr, contacts, checks


@torch.no_grad()
def run(folders, *, checkpoint=None):
    torch.set_num_threads(2)
    checkpoint = Path(checkpoint or p.RELEASE_MOTION).resolve()
    digest = sha256(checkpoint)
    if checkpoint == BASELINE_MOTION and digest != '872bc51a77176fbb01a19b525431b6bcd4ab0c179976c2ca3b7120aaae9d503a':
        raise ValueError('E030 reference checkpoint hash mismatch')
    saved, paired_touch_sha, epoch = p.read_motion_checkpoint(checkpoint, digest)
    step = saved['global_step']
    model, _ = p.load_model(saved)
    assert not model.sampling_object_avoidance
    model.eval()
    model.mix_v2.update(guidance_iterations=24, guidance_final_iterations=192)
    for folder in folders:
        meta = p.read(metadata_file(folder,'manifest.json'))
        sidecars = metadata_dir(folder)
        record, = meta['records']
        p.check_contact_pair(saved, digest, paired_touch_sha, meta['checkpoint_sha256'])
        assert record['start_output_frame'] == 0
        src = (folder/record['input_manifest']).resolve()
        spec = p.read(src)
        floor = spec['ground_height_m']
        mesh_path = (src.parent/spec['mesh']).resolve()
        pose_file = src.parent/'trajectory.npy'
        contact_file = metadata_file(folder, record['contacts_file'])
        assert (sha256(mesh_path),sha256(pose_file),sha256(contact_file)) == (
            record['mesh_sha256'], record['trajectory_sha256'],record['contacts_sha256'])
        mesh = trimesh.load(mesh_path, force='mesh', process=False)
        obj, ct = np.load(pose_file),p.arrays(contact_file)
        with TemporaryDirectory(prefix='stacom-geometry-') as geometry:
            arr, _, _ = sample_sequence(model, mesh, mesh_path, obj, ct, floor, geometry)
        people, _, _ = decode(model.smpl,arr)
        body_faces = np.asarray(model.smpl.faces,dtype=np.int32)
        bodies = list(zip(people,[body_faces]*2,[(.15,.75,.25,1.),(.9,.45,.15,1.)]))
        from utils.rendering import load_clean_mesh,world_vertices
        clean = load_clean_mesh(str(mesh_path))
        # Match the existing contact video, including historical 15-source-fps exports.
        playback_hz = meta.get('playback_source_fps', HZ)
        with encoder(folder/MOTION_VIDEO,playback_hz) as stream:
            follow_offset = record.get('follow_offset')
            if record['camera'] is None and follow_offset is None:
                raise ValueError('Contact render manifest has neither a fixed camera nor a follow offset')
            render_mode(stream,world_vertices(clean,obj),np.asarray(clean.faces,np.int32),
                        follow_offset,record['floor_y'],record['camera'],bodies=bodies)
        expected = len(obj)*30//playback_hz
        assert all(expected == v['decoded_frames'] for v in meta['videos'].values())
        video = verify_video(folder/MOTION_VIDEO,expected,30,SIZE)
        write_json(sidecars/'motion_manifest.json',dict(step=step,epoch=epoch,file=MOTION_VIDEO,
                   checkpoint_sha256=digest,video=video))
        print('VERIFIED',folder/MOTION_VIDEO,video,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+',help='Single-sequence render_smooth_touch outputs')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('-motion', '--motion-model', '--checkpoint', dest='checkpoint', type=Path, metavar='FILE',
                       help=f'Motion checkpoint (default: {p.RELEASE_MOTION.relative_to(ROOT)}).')
    group.add_argument('--baseline', action='store_true', help='Use the optional archived epoch 30 motion checkpoint')
    group.add_argument('--round9-e030', dest='baseline', action='store_true', help=argparse.SUPPRESS)
    args=parser.parse_args()
    run(args.folders, checkpoint=BASELINE_MOTION if args.baseline else args.checkpoint)

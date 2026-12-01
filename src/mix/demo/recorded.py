"""Generate motion videos from a mesh and trajectory or from dataset sequences."""
import argparse
from contextlib import nullcontext
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import trimesh

from mix.demo.metadata import metadata_dir
from mix.demo.outputs import MOTION_VIDEO, RELEASE_CONTACT, RELEASE_MOTION, TRAJECTORY_VIDEO
from mix.demo.render_designed_motion import sample_sequence
from mix.demo.render_smooth_touch import CAMERAS, SIZE, encoder, follow_offset, render_mode, saved_camera
from mix.demo.sequences import DEFAULT_OBJECT_SEQUENCES, records_for_objects
from mix.demo.trajectory_inputs import file_trajectory, load_trajectory, trajectory_records
from mix.demo.runtime import check_contact_pair, decode, load_model, motion_label, read, read_motion_checkpoint
from mix.paths import ROOT, SOURCE_ROOT
from mix.touch.predict import build_fixed_condition, infer
from model.contact import load_checkpoint
from utils.io import sha256, write_json
from utils.rendering import load_clean_mesh, world_vertices
from utils.video import verify_video

VIDEOS = {
    'pred': MOTION_VIDEO,
    'GT': 'motion_from_gt_contacts.mp4',
    'origin': 'recorded_motion.mp4',
}


def render_branch(path, mode, data, ct, model, mesh, mesh_file, clean, vertices, camera,
                  geometry_cache, *, floor, display_floor, relax_contact_root_guard, room=None, physics=False):
    trajectory = data['obj_pose']
    trace = None
    motion = None
    if mode == 'origin':
        if 'pose' in data:
            motion = {key: data[key] for key in ('pose', 'betas', 'trans')}
            motion['joints'] = data['native_joints']
    else:
        if room and room.get('floor_from_resting_object'):
            # This clip rests on the floor before pickup and after set-down.
            # Use one plane for sampling, shadows and reflections throughout the carry.
            floor = float(vertices[..., 1].min())
            shift = np.array([0., floor - display_floor, 0.])
            camera = dict(camera, position=np.asarray(camera['position']) + shift,
                          target=np.asarray(camera['target']) + shift)
            display_floor = floor
        motion, _, _ = sample_sequence(
            model, mesh, mesh_file, trajectory, ct, floor, geometry_cache,
            relax_contact_root_guard=relax_contact_root_guard, physics=physics)
        trace = model.last_guidance_v2
    bodies = []
    if motion is not None:
        people, _, _ = decode(model.smpl, motion)
        body_faces = np.asarray(model.smpl.faces, dtype=np.int32)
        colors = [(0.15, 0.75, 0.25, 1.), (0.9, 0.45, 0.15, 1.)]
        bodies = [(person, body_faces, color) for person, color in zip(people, colors)]
    offset = None if camera else follow_offset(vertices)
    with encoder(path, 30) as stream:
        render_mode(stream, vertices, np.asarray(clean.faces, dtype=np.int32),
                    offset, display_floor, camera, bodies=bodies, room=room)
    verify_video(path, len(trajectory), 30, SIZE)
    return trace


@torch.no_grad()
def run(out, motion, touch, selected, *, objects=None, include_gt=False, include_origin=False,
        relax_contact_root_guard=True, source=None, camera_reference=None, camera_style=None, scene=None,
        direct_input=None, gpu_index=0, physics=False):
    torch.set_num_threads(2)
    if not 0 <= gpu_index < torch.cuda.device_count():
        raise ValueError(f'CUDA device {gpu_index} is unavailable ({torch.cuda.device_count()} visible devices)')
    device = torch.device('cuda', gpu_index)
    dataset = ROOT/'data/smplx/core4d/contacts_10cm'
    files = VIDEOS.copy()
    room = None
    use_core4d = source is None and direct_input is None
    if scene:
        if not use_core4d or camera_reference or camera_style:
            raise ValueError('--scene supplies a recorded trajectory and its fixed room camera')
        room_root = SOURCE_ROOT/'configs/rooms'
        room = read(room_root/'scenes.json')[scene]
        stem = room['asset_stem']
        files = {'pred': f'{stem}.mp4', 'GT': f'{stem}_gt.mp4', 'origin': f'{stem}_origin.mp4'}
        room['background'] = room_root/room['background']
        if not room['background'].is_file():
            raise FileNotFoundError(room['background'])
        if selected is None and objects is None:
            selected = [room['sequence']]
    if use_core4d:
        records = [r for r in read(dataset/'conversion_manifest.json')['records'] if r['split']=='evaluation']
        cameras = read(SOURCE_ROOT/'configs/cameras.json')
        defaults = DEFAULT_OBJECT_SEQUENCES
        output_root = ROOT/'assets' if room else ROOT/'output/video'
        contact_device = device
    else:
        records = [direct_input] if direct_input is not None else trajectory_records(source)
        defaults = {}
        files['origin'] = TRAJECTORY_VIDEO
        output_root = ROOT/'output/demo'
        contact_device = 'cpu'
    if objects is not None:
        if room:
            records = [r for r in records if r['source_id'] == room['sequence']]
            defaults = {}
        records = records_for_objects(records, objects, defaults)
    elif selected:
        records = [r for r in records if r['source_id'] in selected]
        missing = set(selected) - {r['source_id'] for r in records}
        if missing:
            raise ValueError('Unknown sequence(s): ' + ', '.join(sorted(missing)))
    if room and [r['source_id'] for r in records] != [room['sequence']]:
        raise ValueError(f"The {scene} camera is calibrated for {room['sequence']}")
    if not use_core4d and include_gt:
        for row in records:
            gt = row['spec'].get('gt_contacts')
            if not gt or not (row['directory']/gt).is_file():
                raise ValueError(f"{row['source_id']} has no GT contact annotations for -gt")
    modes = ['pred']
    if include_gt:
        modes.append('GT')
    if include_origin:
        modes.append('origin')
    motion_sha = sha256(motion)
    saved, paired_touch_sha, epoch = read_motion_checkpoint(motion, motion_sha)
    touch_sha = sha256(touch)
    check_contact_pair(saved, motion_sha, paired_touch_sha, touch_sha)
    model, _ = load_model(saved, device=device)
    model.mix_v2.update(guidance_iterations=24, guidance_final_iterations=192)
    contacts, version = load_checkpoint(touch, contact_device)
    out = (output_root if out is None else Path(out)).resolve()
    print(f"Motion {motion_label(epoch, saved['global_step'])}: {motion} (SHA-256 {motion_sha})", flush=True)
    print(f"Contact E{version['epoch']:03d}: {touch} (SHA-256 {touch_sha})", flush=True)
    for row in records:
        sid = row['source_id']
        key = row['object']+'/'+sid
        if use_core4d:
            mesh_file = dataset/'mesh'/(row['object']+'.obj')
            camera = cameras[key]
            floor = display_floor = camera['ground_height']
            if room:
                camera = room['camera']
            sequence = np.load(dataset/'sequences'/(sid+'.npz'), allow_pickle=False)
        else:
            mesh_file = row['mesh']
            floor = row['spec']['ground_height_m']
            display_floor = floor - .002
            sequence = nullcontext(load_trajectory(row, include_gt))
        folder = out if room else out/key
        staging_parent = out if room else folder.parent
        staging_parent.mkdir(parents=True, exist_ok=True)
        with sequence as data, \
             TemporaryDirectory(dir=staging_parent, prefix='.render-') as staging, TemporaryDirectory(prefix='stacom-geometry-') as geometry:
            mesh = trimesh.load(mesh_file, force='mesh', process=False)
            clean = load_clean_mesh(str(mesh_file))
            obj = data['obj_pose']
            vertices = world_vertices(clean, obj)
            if not use_core4d:
                reference = camera_reference or (row['object'] if row['object'] in CAMERAS else sid)
                if camera_style == 'experiment' and reference not in CAMERAS:
                    raise ValueError(f'Specify --camera-reference for {sid} to use a fixed experiment camera')
                camera = None
                if camera_style != 'follow' and reference in CAMERAS:
                    camera = saved_camera(reference, vertices, floor)
            conditions = {'pred': infer(contacts, build_fixed_condition(mesh, obj, seed=42), contact_device)}
            if include_gt:
                conditions['GT'] = dict(points_unmasked=data['contact_points'], valid=data['contact_valid'])
            if include_origin:
                conditions['origin'] = None
            stage = Path(staging)
            traces = {}
            for mode in modes:
                trace = render_branch(stage/files[mode], mode, data, conditions[mode],
                                      model, mesh, mesh_file, clean, vertices, camera, geometry,
                                      floor=floor, display_floor=display_floor,
                                      room=room, physics=physics,
                                      relax_contact_root_guard=relax_contact_root_guard)
                if trace is not None:
                    traces[mode] = trace
            cache = metadata_dir(out)/key
            cache.mkdir(parents=True, exist_ok=True)
            with (cache/'publish.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                folder.mkdir(exist_ok=True)
                for mode in modes:
                    (stage/files[mode]).replace(folder/files[mode])
                    if mode in traces:
                        write_json(cache/(mode+'_trace.json'), traces[mode])
        for mode in modes:
            print(folder/files[mode], flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-index', type=int, default=0, help='CUDA device index')
    p.add_argument('--physics', action='store_true', help='Enable stability-driven physics simulation (CMA-ES).')
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument('--mesh', '--obj-mesh', type=Path, help='Object mesh in metres (Y up), paired with --trajectory.')
    inputs.add_argument('--source', type=Path, help='Input collection with one OBJ and trajectory.npy per sequence directory, or a prepared manifest.')
    inputs.add_argument('--scene', choices=('living-room', 'kitchen'), help='Render the matching table or box trajectory inside the reference room.')
    p.add_argument('--trajectory', '--obj-traj', type=Path, help='15 Hz object poses (.npy, T x 4 x 4), paired with --mesh.')
    p.add_argument('--ground-height', type=float, metavar='METRES', help='Ground Y for the supplied mesh and trajectory (default: 0).')
    p.add_argument('--out', type=Path, help='Video root (default: output/video for Core4D, output/demo for custom trajectories, assets with --scene). '
                                            'Room videos go directly in the root as res1.mp4 or res2.mp4. '
                                            'Other videos use <root>/<object>/<sequence>/.')
    p.add_argument('--camera-reference', choices=sorted(CAMERAS), help='Use a saved experiment camera for a custom trajectory.')
    p.add_argument('--camera', choices=('follow', 'experiment'), help='Choose a camera for a custom trajectory. Default: fixed when available.')
    p.add_argument('-contact', '--contact-ckpt', '--contact-model', '--touch', dest='touch', type=Path, metavar='FILE',
                   default=RELEASE_CONTACT, help=f'Contact checkpoint (default: {RELEASE_CONTACT.relative_to(ROOT)}).')
    p.add_argument('-motion', '--motion-ckpt', '--motion-model', '--motion', dest='motion', type=Path, metavar='FILE',
                   default=RELEASE_MOTION, help=f'Motion checkpoint (default: {RELEASE_MOTION.relative_to(ROOT)}).')
    selection = p.add_mutually_exclusive_group()
    selection.add_argument('--sequence', nargs='+', help='Select evaluation IDs or demo sequence directory names. Default: all in the source.')
    selection.add_argument('-object', dest='objects', nargs='*', metavar='MODEL',
                           help='Render one sequence per object. With no names, use the seven Core4D defaults or all objects in --source.')
    p.add_argument('-gt', action='store_true', help='Also render motion generated from annotated contacts.')
    p.add_argument('-origin', action='store_true', help='Also render recorded humans (Core4D) or the input object trajectory (--source).')
    p.add_argument('--relax-contact-root-guard', action=argparse.BooleanOptionalAction, default=True,
                   help='Use the evaluated 6 cm root update limit for clips with active contacts (default).')
    args = p.parse_args()
    if (args.mesh is None) != (args.trajectory is None):
        p.error('Supply --mesh and --trajectory together')
    if args.mesh is None and args.ground_height is not None:
        p.error('--ground-height applies to --mesh and --trajectory')
    if args.mesh is None and args.source is None and (args.camera_reference or args.camera):
        p.error('--camera-reference and --camera apply to custom trajectories')
    if args.camera == 'follow' and args.camera_reference:
        p.error('A fixed --camera-reference requires the experiment camera')
    try:
        direct_input = None
        if args.mesh is not None:
            ground = 0.0 if args.ground_height is None else args.ground_height
            direct_input = file_trajectory(args.mesh, args.trajectory, ground)
        run(args.out, args.motion, args.touch, args.sequence, objects=args.objects, include_gt=args.gt,
            include_origin=args.origin, relax_contact_root_guard=args.relax_contact_root_guard,
            source=args.source, camera_reference=args.camera_reference, camera_style=args.camera, scene=args.scene,
            direct_input=direct_input, gpu_index=args.gpu_index, physics=args.physics)
    except ValueError as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()

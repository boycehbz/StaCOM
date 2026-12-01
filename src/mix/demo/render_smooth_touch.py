"""Predict hand contacts and render the object trajectory."""
from mix.demo.metadata import metadata_dir, metadata_file
from mix.demo.outputs import CONTACT_VIDEO, RELEASE_CONTACT, TRAJECTORY_VIDEO
from mix.demo.sequences import DEFAULT_OBJECT_SEQUENCES
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

# PyOpenGL selects its platform when the rendering dependencies are imported.
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('AITVIEWER_HEADLESS_BACKEND', 'egl')

import numpy as np
import torch
import trimesh

from mix.demo.smooth_trajectory import HZ
from mix.paths import ROOT, SOURCE_ROOT
from utils import rendering
from utils.storage import sha256, validate_trajectory, write_json
from model.contact import load_checkpoint
from mix.touch.predict import build_fixed_condition, infer
from utils.video import verify_video
from aitviewer_core.aitviewer.scene.camera import PinholeCamera
from aitviewer_core.aitviewer.renderables.billboard import Billboard

SIZE = (1920, 1080)
SOURCE = ROOT / 'data/demo_inputs/mix_unseen_short_line3'
CKPT = RELEASE_CONTACT
DIGEST = '90bfe57ae9100f6b37d12c1648aa1308a8e5b63fec50851f55716273611016ff'
CAMERAS = {'box_short_line':'Box023/real_0294', 'board_long_arc':'Board020/real_0591'}
DEFAULT_SEQUENCES = ('Box025',)
CAMERAS.update(box_long_line='Box023/real_0294', board_long_line='Board020/real_0591')
CAMERAS.update({name: f'{name}/{sid}' for name, sid in DEFAULT_OBJECT_SEQUENCES.items()})
CAMERAS['Box025'] = CAMERAS['Box023']


@contextmanager
def encoder(path, playback_hz=30):
    if playback_hz not in (HZ, 30):
        raise ValueError('Expected 15 or 30 source frames per playback second')
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', '1920x1080', '-framerate', str(playback_hz), '-i', '-', '-an', '-vf', 'fps=30',
           '-c:v', 'libx264', '-threads', '3', '-preset', 'veryfast', '-crf', '17',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        yield p.stdin
    finally:
        p.stdin.close()
        if p.wait():
            raise RuntimeError(f'Failed to encode {path}')


def saved_camera(seq, vertices, ground):
    ref = json.loads((SOURCE_ROOT/'configs/cameras.json').read_text())[CAMERAS[seq]]
    position, target = (np.asarray(ref[k], np.float32) for k in ('position', 'target'))
    shift = (vertices.min((0,1)) + vertices.max((0,1)))/2 - target
    shift[1] = ground - ref['ground_height']
    return dict(position=(position+shift).tolist(), target=(target+shift).tolist(), fov=ref['fov'], reference=CAMERAS[seq], sha256=ref['sha256'])


def follow_offset(vertices):
    return np.asarray([1.2, .9, 1.2]) * max(float(np.ptp(vertices, axis=1).max()), 3.)


def add_floor_reflection(viewer, vertices, faces, rgb, floor, opacity):
    height = np.maximum(vertices[..., 1] - floor, 0.)
    mirrored = vertices.copy()
    mirrored[..., 1] = floor - height
    colors = np.empty((*height.shape, 4), np.float32)
    colors[..., :3] = rgb
    colors[..., 3] = opacity * np.exp(-height / .28)
    reflection = rendering.Meshes(mirrored, faces[:, ::-1].copy(), vertex_colors=colors,
                                  name='Floor reflection', cast_shadow=False, pickable=False)
    viewer.scene.add(reflection)


def render_mode(stream, vertices, faces, offset, floor, camera, bodies=(), room=None, *, contact_nodes=()):
    with patch.object(rendering, 'SIZE', SIZE), patch.object(rendering, 'FLOOR_HEIGHT_Y', floor):
        viewer, obj = rendering.viewer_for(rendering.camera_bounds(vertices), vertices, faces)
    try:
        for node in contact_nodes:
            viewer.scene.add(node)
        for person, (body, body_faces, color) in enumerate(bodies):
            if room is not None:
                color = (*room['actor_rgb'][person], 1.)
                add_floor_reflection(viewer, body, body_faces, color[:3], floor, room['reflection_opacity'])
            viewer.scene.add(rendering.Meshes(body, body_faces, color=color, name=f'person{person}', draw_edges=False))
        if camera:
            cam = PinholeCamera(np.array(camera['position']), np.array(camera['target']), *SIZE,
                                fov=camera['fov'], viewer=viewer)
            viewer.scene.add(cam)
            viewer.set_temp_camera(cam)
        else:
            cam = viewer.lock_to_node(obj, offset)
        if room is not None:
            plate = Billboard.from_camera_and_distance(cam, 80., *SIZE, textures=[str(room['background'])],
                                                       name='Room', is_selectable=False)
            viewer.scene.add(plate)
            obj.color = (*room['object_rgb'], 1.)
            add_floor_reflection(viewer, vertices, faces, room['object_rgb'], floor, room['reflection_opacity'])
            viewer.scene.ambient_strength = room['ambient_strength']
            light = viewer.scene.lights[1]
            light.strength = room['key_strength']
            light.elevation = room['key_elevation']
            light.azimuth = room['key_azimuth']
            light.position = -light.direction * 18.
            viewer.scene.lights[0].strength = .42
            # Draw the floor after the opaque room photograph, only where a mesh casts a shadow.
            viewer.scene.floor.material.color = (0., 0., 0., .14)
            viewer.scene.floor.shadow_opacity = .14
        widths = []
        rendering.verify_scene(viewer, obj, vertices)
        for i in range(len(vertices)):
            viewer.scene.current_frame_id = i
            frame = viewer.get_frame().convert('RGB')
            if camera:
                np.testing.assert_allclose(cam.position, camera['position'], atol=1e-6)
                np.testing.assert_allclose(cam.current_target, camera['target'], atol=1e-6)
            else:
                np.testing.assert_allclose(cam.current_target, obj.current_center, atol=1e-6)
                np.testing.assert_allclose(cam.position - cam.current_target, offset, atol=1e-6)
            matrix = cam.get_view_projection_matrix()
            p = vertices[i] @ matrix[:,:3].T + matrix[:,3]
            xy = p[:,:2] / p[:,3,None]
            assert (p[:,3]>0).all() and np.abs(xy).max() < 1
            widths.append(float(np.ptp(xy[:,0])/2))
            stream.write(frame.tobytes())
        return max(widths)
    finally:
        try:
            viewer.scene.release()
            viewer.on_close()
        finally:
            viewer.window.close()
            viewer.window.destroy()


def run(out, cached=None, style='experiment', source=SOURCE, sequences=None, camera_reference=None,
        checkpoint=CKPT, *, include_origin=False):
    out.mkdir(parents=True, exist_ok=True)
    if any((out/name).exists() for name in (CONTACT_VIDEO, TRAJECTORY_VIDEO, 'origin.mp4')):
        raise FileExistsError(f'Contact export already exists in {out}')
    checkpoint = Path(checkpoint).resolve()
    digest = sha256(checkpoint)
    if checkpoint == CKPT and digest != DIGEST:
        raise ValueError('E045 reference checkpoint hash mismatch')
    if cached:
        previous = json.loads(metadata_file(cached,'manifest.json').read_text())
        assert previous['checkpoint_sha256'] == digest
        epoch = previous['epoch']
        records = {r['input']: r for r in previous['records']}
    else:
        torch.set_num_threads(2)
        model, state = load_checkpoint(checkpoint, 'cpu')
        epoch = int(state['epoch'])
    files = {'pred': CONTACT_VIDEO}
    if include_origin:
        files['origin'] = TRAJECTORY_VIDEO
    work = metadata_dir(out)
    work.mkdir(parents=True, exist_ok=True)
    rows, count = [], 0
    with ExitStack() as stack:
        writers = {k: stack.enter_context(encoder(out/v)) for k, v in files.items()}
        for seq in sequences or DEFAULT_SEQUENCES:
            src = source / seq
            info = json.loads((src/'manifest.json').read_text())
            path = (src/info['mesh']).resolve()
            mesh_sha, traj_sha = sha256(path), sha256(src/'trajectory.npy')
            assert mesh_sha == info['mesh_sha256'] and info['physical_hz'] == HZ
            pose = validate_trajectory(np.load(src/'trajectory.npy'))
            target = work/(seq+'_contacts.npz')
            if cached:
                old = records[seq]
                assert (mesh_sha, traj_sha) == (old['mesh_sha256'], old['trajectory_sha256'])
                previous_contacts = metadata_file(cached, old['contacts_file'])
                shutil.copyfile(previous_contacts, target)
                assert sha256(target) == sha256(previous_contacts)
            else:
                mesh = trimesh.load(path, force='mesh', process=False)
                np.savez_compressed(target, **infer(model, build_fixed_condition(mesh, pose, seed=42),'cpu'))
            with np.load(target, allow_pickle=False) as data:
                points, mask = data['points_unmasked'], data['valid'] > .5
                np.testing.assert_array_equal(mask, data['probability'] > .5)
                np.testing.assert_allclose(points, np.einsum('tij,phj->tphi',pose[:,:3,:3],data['fixed_local_point'])
                                           +pose[:,None,None,:3,3],atol=2e-5)
            mesh = rendering.load_clean_mesh(str(path))
            vertices = rendering.world_vertices(mesh, pose)
            faces = np.asarray(mesh.faces, np.int32)
            floor = float(info['ground_height_m']) - .002
            # The same follow camera is reused for two full-height adults.
            offset = follow_offset(vertices)
            camera = saved_camera(camera_reference or seq, vertices, info['ground_height_m']) if style == 'experiment' else None
            coverage = {}
            for mode, stream in writers.items():
                coverage[mode] = render_mode(stream, vertices, faces, offset, floor, camera)
                print(seq, mode, len(pose), flush=True)
            if include_origin:
                assert coverage['origin'] == coverage['pred']
            rows.append(dict(input=seq, source_collection=info.get('source_collection'), input_manifest=os.path.relpath(src/'manifest.json',out),
                             input_frames=len(pose), start_output_frame=count, mesh_sha256=mesh_sha,
                             trajectory_sha256=traj_sha, camera=camera, max_object_width_fraction=coverage['pred'],
                             follow_offset=offset.tolist() if not camera else None, floor_y=floor,
                             contacts_file=target.name, contacts_sha256=sha256(target)))
            count += len(pose)
    videos = {v:verify_video(out/v,count,30,SIZE) for v in files.values()}
    write_json(metadata_dir(out)/'manifest.json',dict(checkpoint=os.path.relpath(checkpoint,out), checkpoint_sha256=digest,
        epoch=epoch, version=style, contacts='raw slots, no GT assignment', contact_markers=False,
        depth_test=True, overlay=False, wrist_lines=False, physical_hz=HZ,
        fps=30, playback_source_fps=30, speed=30/HZ, seed=42, valid_threshold=.5, motion_model=None, guidance=None, postprocessing=False,
        cma=False, records=rows, videos=videos))

    for name in videos:
        print(out/name, flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('-contact', '--contact-model', '--checkpoint', dest='checkpoint', type=Path, metavar='FILE',
                     default=CKPT, help=f'Contact checkpoint (default: {CKPT.relative_to(ROOT)}).')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('-origin', action='store_true', help='Also render the object trajectory without contact markers.')
    cli.add_argument('--reuse',type=Path,help='Verified previous demo with the same meshes, trajectories and checkpoint')
    cli.add_argument('--camera',choices=('experiment','follow'),default='experiment')
    cli.add_argument('--source',type=Path,default=SOURCE)
    cli.add_argument('--sequence',help='Export this single sequence from the source directory')
    cli.add_argument('--camera-reference',choices=CAMERAS,help='Use this known fixed camera for a new object')
    args=cli.parse_args()
    if args.camera=='experiment' and args.sequence and args.sequence not in CAMERAS and not args.camera_reference:
        cli.error('Specify --camera-reference for an object without a saved experiment camera')
    run(args.out.resolve(), args.reuse, args.camera, args.source, [args.sequence] if args.sequence else None,
        args.camera_reference, args.checkpoint, include_origin=args.origin)

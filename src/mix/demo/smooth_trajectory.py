"""Design a smooth object-only carry path for MIX. Units: metres, seconds, Y up."""
import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import trimesh
from mix.demo.ground_route import MIXED, SHAPES, ground_xy, mixed_curvature_for_bow, turn_distance
from mix.paths import ROOT

DATA = ROOT / 'data/smplx/core4d/contacts_10cm'
HZ = 15  # MIX physical timebase; the old 30 fps videos play the same frames faster.
DISTANCES = {'short': .75, 'medium': 2., 'long': 3.5}
CURVES = {'gentle': .2, 'medium': .45, 'tight': .8}  # 1/metre
BEARINGS = {'forward': 0., 'right': 90., 'back': 180., 'left': -90.,
            'north': 0., 'northeast': 45., 'east': 90., 'southeast': 135.,
            'south': 180., 'southwest': 225., 'west': 270., 'northwest': 315.}


def number(value, presets):
    x = presets[value] if value in presets else float(value)
    if not math.isfinite(x):
        raise ValueError(f'Expected a finite value, got {value}')
    return x


def read_mesh(path):
    mesh = trimesh.load(path, force='mesh', process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f'Invalid mesh: {path}')
    return mesh


@lru_cache(maxsize=8)
def speed_reference(object_name=None):
    manifest = DATA / 'conversion_manifest.json'
    records = [r for r in json.loads(manifest.read_text())['records'] if r['split'] == 'train'
               and (object_name is None or r['object'] == object_name)]
    if not records:
        raise ValueError(f'No Core4D training sequences for {object_name!r}')
    centers, horizontal, spatial, sustained = {}, [], [], []
    for r in records:
        name = r['object']
        if name not in centers:
            centers[name] = read_mesh(DATA / 'mesh' / (name + '.obj')).bounds.mean(axis=0)
        with np.load(DATA / 'sequences' / (r['source_id'] + '.npz')) as z:
            pose = z['obj_pose'].astype(np.float64)
        delta = np.diff(pose[:, :3, :3] @ centers[name] + pose[:, :3, 3], axis=0) * HZ
        h = np.linalg.norm(delta[:, [0, 2]], axis=1)
        horizontal.append(h)
        spatial.append(np.linalg.norm(delta, axis=1))
        if len(h) >= HZ:
            sustained.append(float(np.lib.stride_tricks.sliding_window_view(h, HZ).min(-1).max()))
    h = np.concatenate(horizontal)
    moving = h[h > .005 * HZ]
    if not len(moving) or not sustained or max(sustained) <= 0:
        raise ValueError('Insufficient moving training frames for this speed reference')
    return dict(source=str(manifest.relative_to(ROOT)), sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                split='train', object=object_name, sequences=len(records), physical_hz=HZ,
                peak_horizontal_mps=float(h.max()), peak_3d_mps=float(max(x.max() for x in spatial)),
                sustained_cap_mps=max(sustained), presets_mps=dict(zip(
                    ('slow', 'medium', 'fast'), map(float, np.quantile(moving, [.25, .50, .90])))))


@dataclass(frozen=True)
class Stroke:
    length: float
    ramp: float
    cruise: float
    speed: float

    @classmethod
    def design(cls, length, target, accel):
        if length == 0:
            return cls(0., 0., 0., 0.)
        # Quintic smoothstep velocity has maximum slope 1.875.
        ramp = max(.6, 1.875 * target / accel)
        if length / target < ramp:
            ramp = max(.6, math.sqrt(1.875 * length / accel))
            target = min(target, length / ramp)
        return cls(length, ramp, max(0., length / target - ramp), target)

    @property
    def duration(self):
        return 2 * self.ramp + self.cruise

    def position(self, t):
        if self.length == 0:
            return np.zeros_like(t)
        t = np.clip(t, 0, self.duration)

        def rising(dt):
            u = np.clip(dt / self.ramp, 0., 1.)
            return self.speed * self.ramp * u**4 * (2.5 - 3*u + u**2)

        return np.where(t < self.ramp, rising(t),
                        np.where(t < self.ramp + self.cruise, self.speed * (t - self.ramp / 2),
                                 self.length - rising(self.duration - t)))


def timed_strokes(length, lift, duration, hold):
    """Fit concurrent lift/carry/lower strokes to a physical clip, including the last sample's exposure."""
    if not np.isfinite(duration) or not 0 < duration <= 2048/HZ:
        raise ValueError('Duration must fit within 2048 frames')
    frames = round(duration * HZ)
    active = (frames-1)/HZ - 2*hold
    if frames < 3 or active < 3/HZ:
        raise ValueError('Duration leaves too few moving frames after the holds')
    t = np.arange(frames)/HZ
    u = np.clip((t-hold)/active, 0., 1.)
    move_start = .05 * active
    move_time = active-2*move_start
    ramp = .20*move_time
    carry = Stroke(length, ramp, move_time-2*ramp, length/(move_time-ramp))
    s = carry.position(t-hold-move_start)

    def ease(x):
        x = np.clip(x,0.,1.)
        return x**3*(10. + x*(-15. + 6.*x))

    h = lift * (ease(u/.34) - ease((u-.66)/.34))
    return s, h, carry.speed


def curvature_for_bow(length, bow):
    """Invert sagitta for a circular ground path of fixed arc length, up to a semicircle."""
    if not 0 < bow <= length / np.pi:
        raise ValueError(f'Ground-plane bow must be positive and at most {length / np.pi:.4f} m for this distance')
    lo, hi = 0., np.pi / length
    for _ in range(55):
        k = (lo + hi) / 2
        if 2 * np.sin(k * length / 4)**2 / k < bow:
            lo = k
        else:
            hi = k
    return (lo + hi) / 2


def make_path(mesh, reference, *, distance='medium', speed=None, heading=None,
              shape='line', curvature=None, turn=None, lift=.45, hold=None, ground=0., rotation=None,
              duration=None, pace_window=None, pace_profile='phased', carry_quantile=.93, phase_horizontal_limit=None,
              planar_bow=None, curve_fraction=None, sketch_points=None, bend_start=None,
              bend_span=None, bend_angle=None, entry_heading=None):
    length = number(distance, DISTANCES)
    if pace_window is not None and (duration is not None or speed is not None or hold is not None):
        raise ValueError('Recorded pace controls speed, duration and endpoint easing; use --pace-window for its time range')
    if hold is None:
        hold = 0. if pace_window is not None else (2/HZ if duration is not None else .6)
    requested = (reference['sustained_cap_mps'] if speed is None and (duration is not None or pace_window is not None)
                 else number('medium' if speed is None else speed, reference['presets_mps']))
    bearing = number('forward' if heading is None else heading, BEARINGS)
    if not (length > 0 and requested > 0 and np.isfinite([lift, hold, ground]).all()
            and lift >= 0 and hold >= 0):
        raise ValueError('Distance/speed must be positive; lift/hold finite and non-negative')
    if shape not in (*SHAPES,'sketch','corner') or turn not in (None, 'left', 'right'):
        raise ValueError('Unknown path shape or turn direction')
    sketch=corner=None
    if shape=='corner':
        from mix.demo.corner_route import CornerRoute
        if any(v is not None for v in (curvature,curve_fraction,planar_bow)) or (entry_heading is not None and heading is not None):
            raise ValueError('Use bend-start/span/angle for corner and choose either heading (chord) or entry-heading')
        corner=CornerRoute(length,bend_start,bend_span,bend_angle,turn or 'right',
                           78. if entry_heading is None else number(entry_heading,BEARINGS),
                           None if heading is None else bearing)
        bearing=corner.heading_deg
    elif any(v is not None for v in (bend_start,bend_span,bend_angle,entry_heading)):
        raise ValueError('Bend and entry-heading options require --shape corner')
    if shape=='sketch':
        from mix.demo.sketch_route import SketchRoute
        if (sketch_points is None or pace_window is None or pace_profile!='phased' or heading not in (None,'forward') or
                any(v is not None for v in (turn,curvature,curve_fraction,planar_bow))):
            raise ValueError('Sketch takes its direction and bend from --sketch-points and requires phased --dataset-pace')
        sketch=SketchRoute(sketch_points,length)
        bearing=sketch.heading_deg
    elif sketch_points is not None:
        raise ValueError('--sketch-points requires --shape sketch')
    if shape in MIXED:
        curve_fraction = .65 if curve_fraction is None else curve_fraction
        if not 0 < curve_fraction < 1:
            raise ValueError('Curve fraction must be strictly between zero and one')
    elif curve_fraction is not None:
        raise ValueError('Curve fraction requires arc-line or line-arc')
    if shape == 'line' and (curvature is not None or turn is not None or planar_bow is not None):
        raise ValueError('Choose a curved shape with curvature, planar bow or turn')
    if planar_bow is not None:
        if curvature is not None:
            raise ValueError('Choose either curvature or planar bow')
        curvature = (mixed_curvature_for_bow(shape,length,curve_fraction,planar_bow)
                     if shape in MIXED else curvature_for_bow(length, planar_bow))
    constant_arc=shape not in ('line','sketch','corner')
    k = number(curvature if curvature is not None else 'medium', CURVES) if constant_arc else 0.
    effective_length = turn_distance(curve_fraction*length) if shape in MIXED else length
    if (constant_arc and k <= 0) or k * effective_length > np.pi + 1e-10:
        raise ValueError('An arc needs positive curvature and a total turn <= 180 degrees; reduce distance or curvature')
    k = -k if turn == 'left' else k
    cap = reference['sustained_cap_mps']
    max_k=float(corner.kappa.max()) if corner else abs(k)
    target = min(requested, cap, math.sqrt(.65 / max_k) if max_k else math.inf)
    provenance = None
    phased = pace_window is not None and pace_profile == 'phased'
    if phase_horizontal_limit is not None and (
            not phased or not np.isfinite(phase_horizontal_limit) or phase_horizontal_limit <= 0):
        raise ValueError('A phase horizontal speed limit must be positive and requires the phased dataset pace')
    if phased:
        from mix.demo.phase_pace import phase_strokes
        target = min(reference['peak_horizontal_mps'], math.sqrt(.65 / abs(k)) if k else math.inf)
        if phase_horizontal_limit is not None:
            target = min(target, phase_horizontal_limit)
        s, h, provenance = phase_strokes(reference, length, lift, pace_window, target, carry_quantile, sketch or corner)
        target = min(target, provenance['train_step_max_mps'][1])
        n = len(s)-1
        hold = provenance['hold_each_s']
    elif pace_window is not None:
        from mix.demo.recorded_pace import recorded_strokes
        s,h,provenance=recorded_strokes(reference,length,lift,pace_window,min(target,reference['peak_horizontal_mps']),
                                        min(cap,reference['peak_3d_mps']))
        n=len(s)-1
    elif duration is not None:
        s, h, cruise = timed_strokes(length, lift, duration, hold)
        if cruise > target + 1e-6:
            raise ValueError(f'Duration requires {cruise:.3f} m/s horizontal speed; limit {target:.3f}. '
                             'Use a longer duration, shorter path or a higher permitted speed.')
        n = len(s)-1
    else:
        carry = Stroke.design(length, target * (1 - 1e-5), .95)
        vertical = Stroke.design(lift, min(target, .45) * (1 - 1e-5), .8)
        blend = .5 * min(carry.ramp, vertical.ramp)
        up = hold
        move = up + vertical.duration - blend
        down = move + carry.duration - blend
        end = down + vertical.duration + hold
        if not math.isfinite(end) or end * HZ > 2047:
            raise ValueError('Requested trajectory exceeds this demo generator’s 2048-frame budget')
        n = math.ceil(end * HZ)
        t = np.linspace(0., end, n+1)
        s = carry.position(t-move)
        h = vertical.position(t-up) - vertical.position(t-down)
    rot = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    if rot.shape != (3, 3) or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rot), 1.):
        raise ValueError('Initial rotation must be a rigid right-handed 3x3 matrix')
    local = mesh.bounds.mean(axis=0)
    bottom = (mesh.vertices @ rot[1]).min()
    poses = np.tile(np.eye(4), (n+1, 1, 1))
    poses[:, :3, :3] = rot
    # Two floor-plan coordinates drive translation. Lift only affects world Y.
    route=sketch or corner
    plan = route.xy(s) if route else ground_xy(s,length,bearing,shape,k,curve_fraction)
    poses[:, 0, 3] = plan[:, 0] - (rot @ local)[0]
    poses[:, 2, 3] = plan[:, 1] - (rot @ local)[2]
    poses[:, 1, 3] = ground-bottom+h
    poses = poses.astype(np.float32)
    center = poses[:, :3, :3].astype(float) @ local + poses[:, :3, 3]
    delta = np.diff(center, axis=0)
    velocity = delta * HZ
    xy = center[:, [0, 2]] - center[0, [0, 2]]
    direction = xy[-1] / np.linalg.norm(xy[-1])
    bow = abs(xy[:, 0]*direction[1] - xy[:, 1]*direction[0]).max()
    v = np.linalg.norm(velocity, axis=-1)
    horiz = np.linalg.norm(delta[:, [0, 2]], axis=-1)
    clearance = poses[:, 1, 3].astype(float) + (mesh.vertices @ poses[0, 1, :3].astype(float)).min() - ground
    speed_limit = reference['peak_3d_mps'] if phased else min(cap, requested, reference['peak_3d_mps'])
    if v.max() > speed_limit + 1e-6:
        raise ValueError(f'Combined lift and travel reach {v.max():.3f} m/s; '
                         f'limit {speed_limit:.3f}. Increase duration or reduce distance/lift.')
    if (not np.isfinite(poses).all() or horiz.max()*HZ > min(reference['peak_horizontal_mps'],target) + 1e-6
            or clearance.min() < -1e-5 or abs(clearance[-1]) > 1e-5):
        raise ValueError('Export failed the speed or floor check')
    info = dict(shape=shape, heading_deg=bearing, heading_convention='end from start: +Z=0, +X=90',
                turn=(turn or 'right') if k else None, curvature_per_m=abs(k), turn_deg=math.degrees(abs(k)*effective_length),
                distance_m=length, sampled_horizontal_length_m=float(horiz.sum()), lift_m=lift,
                requested_planar_bow_m=planar_bow, sampled_planar_bow_m=float(bow),
                ground_height_m=ground, hold_s=hold, requested_mps=requested, allowed_carry_mps=target,
                peak_horizontal_mps=float(horiz.max()*HZ), peak_3d_mps=float(v.max()),
                peak_acceleration_mps2=float(np.linalg.norm(np.diff(velocity, axis=0)*HZ, axis=1).max()),
                minimum_clearance_m=float(clearance.min()), frames=n+1, duration_s=n/HZ, clip_duration_s=(n+1)/HZ,
                requested_duration_s=duration, timing='coordinated' if duration is not None else 'speed_driven', physical_hz=HZ,
                object_orientation='fixed', speed_reference=reference)
    if sketch:
        start,end=sketch.end_headings_deg
        info.update(curvature_per_m=float(sketch.kappa.max()),turn_deg=abs(end-start),
                    turn='right' if end>start else 'left' if end<start else None,
                    sketch=dict(landmarks_xy_m=sketch.landmarks.tolist(),metres_per_pixel=sketch.scale,
                                first_heading_deg=start,last_heading_deg=end,
                                peak_lateral_mps2=float(sketch.lateral_acceleration(s,HZ).max())))
    if corner:
        info.update(curvature_per_m=max_k,turn_deg=corner.params['bend_angle_deg'],turn=turn or 'right',
                    corner={**corner.params,'peak_lateral_mps2':float(corner.lateral_acceleration(s,HZ).max())})
    if shape in MIXED:
        join=length*(curve_fraction if shape=='arc-line' else 1-curve_fraction)
        info['segments']=dict(curve_fraction=curve_fraction, curve_m=curve_fraction*length,
            straight_m=(1-curve_fraction)*length, join_m=join,
            join_frame=int(np.searchsorted(s,join)),
            join_plan_xy=ground_xy([join],length,bearing,shape,k,curve_fraction)[0].tolist())
    if phased:
        info.update(timing='training_phase_pace', requested_mps=None, phase_pace=provenance)
    elif provenance:
        info.update(timing='recorded_horizontal_pace',recorded_pace=provenance)
    return poses, center, clearance, info


def save_preview(path, center, clearance, *, straight_reference=True):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 3.6), layout='constrained')
    top, speed = fig.subplots(1, 2)
    if straight_reference:
        top.plot(center[[0, -1], 0], center[[0, -1], 2], '--', color='#854c40', label='Straight reference')
    top.plot(center[:, 0], center[:, 2], color='#256b9a')
    top.scatter(center[[0, -1], 0], center[[0, -1], 2], c=['#2c845c', '#b74431'], zorder=3)
    top.set(xlabel='Plan X (world X, m)', ylabel='Plan Y (world Z, m)', title='Object centre, seen from above', aspect='equal')
    top.margins(.15)
    times = np.arange(len(center))/HZ
    speed.plot((times[1:]+times[:-1])/2, np.linalg.norm(np.diff(center, axis=0), axis=1)*HZ,
               color='#256b9a', label='3D speed (m/s)')
    speed.plot(times, clearance, color='#a85d28', label='Floor clearance (m)')
    speed.set(xlabel='Physical time (s)', title='Carry profile')
    speed.legend()
    for ax in (top, speed):
        ax.grid(alpha=.25)
    fig.savefig(path, dpi=145)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    obj = p.add_mutually_exclusive_group(required=True)
    obj.add_argument('--object', help='Core4D mesh name, case-sensitive, e.g. Board020')
    obj.add_argument('--mesh', type=Path, help='External mesh in metres, Y up')
    p.add_argument('--out', type=Path, required=True, help='New output directory')
    p.add_argument('--distance', default='medium', help='short/medium/long or metres along the ground path')
    p.add_argument('--speed', help='slow/medium/fast or m/s; with --duration this is a ceiling')
    p.add_argument('--duration', type=float, help='Physical duration including rests, quantized to 15 Hz')
    p.add_argument('--dataset-pace',action='store_true',help='Time lift, carry and descent from training sequences (default clip 4-5 s)')
    p.add_argument('--pace-profile', choices=('phased','window'), help='phased (default) or legacy window transfer')
    p.add_argument('--carry-quantile', type=float, help='Target training quantile for phased horizontal carry (default .93)')
    p.add_argument('--phase-horizontal-limit', type=float, help='Additional horizontal speed ceiling (m/s) for phased pace')
    p.add_argument('--pace-window',type=float,nargs=2,metavar=('MIN','MAX'),help='Permitted clip seconds with --dataset-pace')
    p.add_argument('--heading', help='Overall chord: compass name or degrees clockwise from north (+Z)')
    p.add_argument('--shape', choices=(*SHAPES,'sketch','corner'), default='line')
    p.add_argument('--bend-start',type=float,help='Corner: fraction of the path before the main bend (default .40)')
    p.add_argument('--bend-span',type=float,help='Corner: fraction spent in the main bend (default .16); remainder is straight')
    p.add_argument('--bend-angle',type=float,help='Corner: total change of heading in degrees (default 88)')
    p.add_argument('--entry-heading',help='Corner: initial direction, default 78 degrees; alternative to --heading')
    p.add_argument('--sketch-points',type=Path,help='JSON with ordered points_px from a top view, right=east, down=south')
    p.add_argument('--curve-fraction',type=float,help='Fraction of ground distance spent turning on a mixed path (default .65)')
    bending=p.add_mutually_exclusive_group()
    bending.add_argument('--curvature', help='Peak turning curvature: gentle/medium/tight or inverse metres')
    bending.add_argument('--planar-bow', type=float, help='Maximum horizontal centre offset from the start-end chord, metres')
    p.add_argument('--turn', choices=['left', 'right'], help='arc turn sense, default right')
    p.add_argument('--lift', type=float, default=.45, help='vertical clearance gained in metres')
    p.add_argument('--ground', type=float, default=0., help='world floor Y in metres')
    p.add_argument('--hold', type=float, help='seconds at rest at each end; timed default 2/15, untimed .6')
    p.add_argument('--initial-pose', type=Path, help='Optional .npy 4x4 or Tx4x4: use first orientation only')
    p.add_argument('--speed-reference', help='Use one named Core4D training object for caps and presets')
    a = p.parse_args()
    mesh_path = (a.mesh or DATA / 'mesh' / (a.object + '.obj')).resolve()
    if not mesh_path.is_file():
        p.error(f'No mesh at {mesh_path}')
    if a.out.exists():
        p.error(f'Output already exists: {a.out}')
    rotation = None
    try:
        if a.initial_pose:
            initial = np.load(a.initial_pose, allow_pickle=False)
            if initial.ndim == 3 and len(initial):
                initial = initial[0]
            if initial.shape != (4, 4):
                raise ValueError('Expected an initial .npy pose with shape 4x4 or Tx4x4')
            rotation = initial[:3, :3]
        if (a.pace_window or a.pace_profile or a.carry_quantile is not None) and not a.dataset_pace:
            p.error('Pace options require --dataset-pace')
        if a.carry_quantile is not None and a.pace_profile == 'window':
            p.error('--carry-quantile applies to the phased profile only')
        ref_name=a.speed_reference or (a.object if a.dataset_pace else None)
        if a.dataset_pace and not ref_name:
            p.error('Supply --speed-reference for an external mesh when using --dataset-pace')
        sketch_points=json.loads(a.sketch_points.read_text())['points_px'] if a.sketch_points else None
        poses, center, clearance, info = make_path(read_mesh(mesh_path), speed_reference(ref_name),
            distance=a.distance, speed=a.speed, heading=a.heading, shape=a.shape, curvature=a.curvature,
            turn=a.turn, lift=a.lift, hold=a.hold, ground=a.ground, rotation=rotation, duration=a.duration,
            pace_window=(a.pace_window or (4.,5.)) if a.dataset_pace else None,
            pace_profile=a.pace_profile or 'phased', carry_quantile=.93 if a.carry_quantile is None else a.carry_quantile,
            phase_horizontal_limit=a.phase_horizontal_limit, planar_bow=a.planar_bow, curve_fraction=a.curve_fraction,
            sketch_points=sketch_points,bend_start=a.bend_start,bend_span=a.bend_span,
            bend_angle=a.bend_angle,entry_heading=a.entry_heading)
    except ValueError as e:
        p.error(str(e))
    a.out.mkdir(parents=True, exist_ok=False)
    if a.sketch_points:
        info['sketch']['source']=os.path.relpath(a.sketch_points.resolve(),a.out)
    np.save(a.out/'trajectory.npy', poses, allow_pickle=False)
    np.savetxt(a.out/'ground_plan.csv', np.column_stack((np.arange(len(poses)),center[:,0],center[:,2],clearance)),
               delimiter=',', fmt=('%d','%.9f','%.9f','%.9f'),
               header='frame,plan_x_world_x_m,plan_y_world_z_m,mesh_bottom_clearance_m', comments='')
    save_preview(a.out/'preview.png', center, clearance, straight_reference=a.shape not in (*MIXED,'sketch','corner'))
    info.update(mesh=os.path.relpath(mesh_path, a.out), mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
                initial_pose=os.path.relpath(a.initial_pose.resolve(), a.out) if a.initial_pose else None)
    (a.out/'manifest.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    print(f"{a.out}: {len(poses)} frames @ {HZ} Hz, {info['clip_duration_s']:.2f} s clip, "
          f"observed 3D peak {info['peak_3d_mps']:.3f} m/s")


if __name__ == '__main__':
    main()

"""MIX sampling, body export and checks shared by CLI rendering."""
import json
import numpy as np
import torch
from mix.paths import ROOT, rebase
from mix.demo.outputs import RELEASE_MOTION
from mix.motion.contact_support import load_model
from mix.motion.conditioning import inputs
from utils.distance import geometry_cache
from mix.motion.objectives.raw_constraints import contact_geometry
from utils.foot_geometry import raw_rotations
from utils.rotation_conversions import matrix_to_axis_angle



# The compact release predates embedded contact and epoch metadata. Its digest
# and contact pairing are taken from the completed 35-sequence experiment.
CONTINUED_MOTION_SHA = 'd30c795b6bf498a6efeaf3ba87dfb48682a57fd636cb7c6d421184a510509ca9'
REFERENCE_TOUCH_SHA = '90bfe57ae9100f6b37d12c1648aa1308a8e5b63fec50851f55716273611016ff'


def read_motion_checkpoint(path, digest):
    from mix.training_metadata import unpack_checkpoint
    saved = unpack_checkpoint(torch.load(str(path), map_location='cpu', weights_only=False, mmap=True))
    if saved.get('format') == 'stacom_motion_inference':
        return saved, saved['contact']['sha256'], saved['display_epoch']
    if digest == CONTINUED_MOTION_SHA and saved['global_step'] == 40032:
        # The archived model stores its statistics and priors under one absolute
        # root. Resolve those references in this checkout even for a single clip.
        config = saved['model_config']
        origin, _, _ = config['motion_mean_path'].rpartition('/mix_result/')
        saved['model_config'] = rebase(config, (origin + '/',))
        return saved, REFERENCE_TOUCH_SHA, None
    if not saved['model_config'].get('sampling_adjacent_v62'):
        raise ValueError('Expected a supported MIX motion checkpoint')
    return saved, saved['contact']['sha256'], saved['epoch'] + 1


def check_contact_pair(saved, motion_digest, training_contact, actual_contact):
    if actual_contact == training_contact:
        return
    # E025 was evaluated with the fixed E045 contacts. A compact inference
    # export carries the SHA of its source training checkpoint.
    source = saved.get('source_sha256') if saved.get('format') == 'stacom_motion_inference' else motion_digest
    accepted_motion = '4c82d5e297a1ce9f22a0079fff88997f8eb7ad8e6d4d19527cc0bf0d2bf3fa03'
    if source == accepted_motion and actual_contact == REFERENCE_TOUCH_SHA:
        return
    raise ValueError(
        f'Contact checkpoint SHA-256 {actual_contact} does not match this motion model. '
        f'The contact checkpoint used in training has SHA-256 {training_contact}. '
        'Select matching weights with -contact and -motion.'
    )


def motion_label(epoch, step):
    return f'E{epoch:03d}' if epoch is not None else f'step {step}'


def read(path):
    return json.loads(path.read_text())

def arrays(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}


@torch.no_grad()
def decode(body,arr):
    people=[];joints=[]
    for actor in range(arr['pose'].shape[1]):
        vv=[];jj=[]
        for start in range(0,len(arr['pose']),24):
            end=start+24
            b=body.output(*[torch.from_numpy(arr[k][start:end,actor]).to(body.model.v_template.device) for k in ('betas','pose','trans')])
            vv.append(b.vertices.cpu().numpy());jj.append(b.joints.cpu().numpy())
        people.append(np.concatenate(vv));joints.append(np.concatenate(jj))
    j=np.stack(joints,1)
    if 'joints' in arr:
        error=float(np.linalg.norm(j-arr['joints'],axis=-1).max())
        if error>3e-4:raise ValueError('Body decode mismatch '+str(error))
    else:error=0.
    return people,j,error


@torch.no_grad()
def export(model,x,data,template,contacts,slot):
    pose=matrix_to_axis_angle(raw_rotations(x)).flatten(-2).transpose(0,1).cpu().numpy()
    arr=dict(pose=pose,betas=x[...,312:322].transpose(0,1).cpu().numpy(),trans=(x[...,322:325]+data['motion_frame'][...,:3,3]).transpose(0,1).cpu().numpy(),obj_pose=template['obj_pose'],contact_points=contacts['points_unmasked'],contact_valid=contacts['valid'],ground_height=template['ground_height'],fps=np.asarray(30))
    if slot is not None:
        for k in ('pose','betas','trans','contact_points','contact_valid'):arr[k]=arr[k][:,slot:slot+1]
    _,arr['joints'],_=decode(model.smpl,arr)
    st=contact_geometry(model,x,data);actors=[]
    for actor in ([0,1] if slot is None else [slot]):
        hands=[]
        for hand in (0,1):
            mask=st['active'][actor,:,hand]>.5;d=st['distance'][actor,:,hand][mask]
            hands.append(dict(hand=hand,active_frames=int(mask.sum()),mean_cm=float(d.mean()*100) if len(d) else None,p95_cm=float(torch.quantile(d,.95)*100) if len(d) else None,within10cm=float((d<=.1).float().mean()) if len(d) else None))
        actors.append(dict(actor=actor,hands=hands))
    return arr,dict(actors=actors)


def object_samples(mesh, count=6000):
    rng=np.random.default_rng(53)
    triangles=np.asarray(mesh.triangles)
    ids=rng.choice(len(triangles),count,p=mesh.area_faces/mesh.area_faces.sum())
    u=rng.random((count,2));u[u.sum(-1)>1]=1-u[u.sum(-1)>1]
    return triangles[ids,0]+u[:,:1]*(triangles[ids,1]-triangles[ids,0])+u[:,1:]*(triangles[ids,2]-triangles[ids,0])


def check_export(motion,data,arr):
    expected=dict(pose=matrix_to_axis_angle(raw_rotations(motion)).flatten(-2).transpose(0,1).cpu().numpy(),
        betas=motion[...,312:322].transpose(0,1).cpu().numpy(),
        trans=(motion[...,322:325]+data['motion_frame'][...,:3,3]).transpose(0,1).cpu().numpy())
    errors={k:float(abs(arr[k]-v).max()) for k,v in expected.items()}
    assert max(errors.values())<2e-5,errors
    return dict(sampled_tensor_export_errors=errors,final_postprocessing_absent=True)


def checked_trace(trace, *, physics=False):
    assert trace['enabled'] and trace['contact_mask_unchanged'] and not trace['gt_pose_supplied']
    assert not trace['postprocess'] and trace['cma'] == physics
    support = trace['support_guidance']
    assert support['initialized'] and support['preserve_adjacent_stride'] and not support['object_avoidance']
    assert [(r['step'], r['iterations']) for r in trace['applied']] == [(43,24),(47,24),(50,192)]
    assert all('object_max' not in r['future_root_guard']['baseline'] for r in trace['applied'])


def check_motion(arr, obj, ct):
    assert np.array_equal(arr['obj_pose'], obj)
    for k, v in [('contact_points','points_unmasked'), ('contact_valid','valid')]:
        assert np.array_equal(arr[k], ct[v]), k
    assert arr['pose'].shape[:2] == (len(obj), 2)
    assert all(np.isfinite(arr[k]).all() for k in ('pose', 'trans', 'betas', 'joints'))

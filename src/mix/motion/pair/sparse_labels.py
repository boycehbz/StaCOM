import numpy as np

import torch

from scipy.ndimage import gaussian_filter1d

from mix.motion.gait.event_book import MAX_EVENTS

TEMPORAL_KEYS=('pose','betas','trans','native_joints','joints','gt_sole_height',
    'contact_points','contact_normals','contact_valid','root_pelvis_world','arm_chain_length_m','leg_chain_length_m',
    'motion_frame','frame_valid','obj_pose','obj_bps','obj_points','hand_label_valid','wrist_label_valid',
    'grasp_valid','hold_valid','gt_palm_surface_error_m','conditioning_contact_points',
    'conditioning_contact_normals','conditioning_contact_valid')

def split_pair(pair,max_frames=240):
    """Explicit training windows retain one shared origin and full-seq contacts."""
    n=int(pair[0]['frame_valid'].sum());chunks=[]
    for a in range(0,n,max_frames):
        z=min(n,a+max_frames)
        if z-a<6 and chunks:
            # Avoid an unrepresentable tiny final window.
            previous=chunks.pop();a=previous[0]
        chunk=[{k:(v[a:z].clone() if k in TEMPORAL_KEYS else v) for k,v in person.items()} for person in pair]
        chunks.append((a,z,chunk))
    return chunks

def representable_pairs(pair,max_frames=120,offset=0):
    """Split dense motion until every event fits; never truncate step labels."""
    for start,end,part in split_pair(pair,max_frames=max_frames):
        try:
            labelled,_=relabel_pair(part)
            yield offset+start,offset+end,labelled
        except ValueError as error:
            if 'More sparse events than representable' not in str(error) or end-start<12:raise
            yield from representable_pairs(part,max_frames=max(6,(end-start)//2),offset=offset+start)

def intervals(mask):
    edge=np.diff(np.r_[False,mask,False].astype(np.int8))
    return list(zip(np.where(edge==1)[0],np.where(edge==-1)[0]))

def extract(feet,sole,fps=30.):
    feet=np.asarray(feet);sole=np.asarray(sole);n=len(feet)
    smooth=gaussian_filter1d(feet,1.,axis=0)
    speed=np.linalg.norm(np.gradient(smooth[:,:,[0,2]],axis=0),axis=-1)*fps
    events=[]
    for side in (0,1):
        moving=speed[:,side]>.18
        # Bridge a single noisy frame, never a measured support interval.
        for a,z in intervals(~moving):
            if a>0 and z<n and z-a<=1:moving[a:z]=True
        for a,z in intervals(moving):
            if z-a<3:continue
            while a>0 and speed[a-1,side]>.10:a-=1
            while z<n and speed[z,side]>.10:z+=1
            end=min(z,n-1)
            travel=float(np.linalg.norm((smooth[end,side]-smooth[a,side])[[0,2]]))
            if travel<.06:continue
            # All selected intervals must be representable by the event head.
            if z-a<6:
                extra=6-(z-a);a=max(0,a-(extra+1)//2);z=min(n,z+extra//2)
            if z-a<6:continue
            peak=int(np.argmax(sole[a:z,side])+a)
            peak=int(np.clip(peak,a+3,z-3))
            event=dict(side=side,start=int(a),peak=peak,end=int(z),travel=travel,
                height=float(max(0.,sole[a:z,side].max())),censored=[bool(a==0),bool(z==n)])
            if events and events[-1]['side']==side and a<=events[-1]['end']:
                previous=events[-1]
                previous['end']=int(max(previous['end'],z))
                previous['peak']=int(np.clip(peak,previous['start']+3,previous['end']-3))
                previous['height']=max(previous['height'],event['height'])
                previous['censored'][1]=bool(z==n)
            else:events.append(event)
    events.sort(key=lambda x:(x['start'],x['peak'],x['side']))
    # Walking uses at most one swinging foot. Resolve overlapping evidence at
    # its midpoint, preserving quiet gaps and rejecting unrepresentable clips.
    cleaned=[];overlap_removed=0
    for e in events:
        e=dict(e,censored=list(e['censored']))
        if cleaned and e['start']<=cleaned[-1]['end']:
            old=cleaned[-1];split=int((old['peak']+e['peak'])//2)
            if split-old['start']<6 or e['end']-(split+1)<6:
                overlap_removed+=1
                continue
            old['end']=split;old['peak']=int(np.clip(old['peak'],old['start']+3,split-3))
            old['censored'][1]=False;e['start']=split+1
            e['peak']=int(np.clip(e['peak'],e['start']+3,e['end']-3));e['censored'][0]=False
        cleaned.append(e)
    if len(cleaned)>MAX_EVENTS:raise ValueError('More sparse events than representable; split sequence explicitly')
    return cleaned,dict(overlap_rejected=overlap_removed,max_duration=max([e['end']-e['start'] for e in cleaned],default=0))

def relabel_pair(pair):
    result=[];audit=[]
    for actor,data in enumerate(pair):
        d=dict(data);n=int(d['frame_valid'].sum());j=d['native_joints'][:n].numpy()
        feet=j[:,60:66].reshape(n,2,3,3).mean(2)
        events,detail=extract(feet,d['gt_sole_height'][:n].numpy())
        values={k:torch.zeros(MAX_EVENTS) for k in ('start','peak','end','height')}
        values.update(count=torch.tensor(len(events)),first=torch.tensor(events[0]['side'] if events else 0),
            side=torch.zeros(MAX_EVENTS,dtype=torch.long),landing=torch.zeros(MAX_EVENTS,2),
            censored=torch.zeros(MAX_EVENTS,2),travel=d['event_target_travel'].clone())
        for k,e in enumerate(events):
            for name in ('start','peak','end','height','side'):values[name][k]=e[name]
            values['censored'][k]=torch.tensor(e['censored'])
        d.update({'event_target_'+k:v for k,v in values.items()});result.append(d)
        old=int(data['event_target_count']);dur=data['event_target_end'][:old]-data['event_target_start'][:old]
        audit.append(dict(actor=actor,old_count=old,new_count=len(events),old_max_duration=float(dur.max()) if old else 0.,
            events=events,**detail))
    return result,audit

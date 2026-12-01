import torch

def inference(data):
    out={k:data[k] for k in ('obj_pose','obj_bps','obj_points','motion_frame','ground_height','frame_valid','_paired_people')}
    for k in ('points','valid','normals'):out['contact_'+k]=data['conditioning_contact_'+k]
    return out

def atomic_save(value,path):
    temp=path.with_suffix('.tmp.pkl');torch.save(value,temp);temp.replace(path)

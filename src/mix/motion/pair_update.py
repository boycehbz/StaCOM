import torch

from mix.motion.pair_branches import setup,branch

from mix.motion.pair.coupled_generation import enable,gt_condition,pred_rollout,VERSION

from mix.motion.pair.training_schedule import branches,configure,description,NAMES

from mix.motion.pair.training_compute import budget as rollout_budget, configure as configure_compute, settings as compute_settings

def update(model,amp,budget,optimizer,data,epoch,step):
    model.train();optimizer.zero_grad(set_to_none=True)
    schedule=getattr(model,'training_schedule_v26','legacy');active=branches(step,schedule)
    logged={}
    if active['supervised']:
        logged,_=branch(model,amp,budget,gt_condition(data),epoch,roll=False)
        required={'flow_loss','pose_l1_loss','planner_count','planner_time','planner_side','planner_terminal'}
        if not required<=logged.keys():raise RuntimeError('Direct supervision is incomplete')
    if active['gt_rollout']:
        auxiliary,_=branch(model,amp,budget,gt_condition(data),epoch,roll=True)
        # Keep historical legacy metric names for exact reference comparisons.
        logged.update({('gt_rollout_'+k if active['supervised'] else k):v for k,v in auxiliary.items()})
    if active['pred_rollout']:
        losses,motion=pred_rollout(model,data,*rollout_budget(model))
        real,fake,ids=amp.prepare(model,motion,data)
        dm=amp.discriminator_step(real,fake)
        adversarial=amp.generator_loss(fake,epoch)*.5
        cost=sum(losses.values())*.5
        if not torch.isfinite(cost+adversarial):raise RuntimeError('Nonfinite Pred objective')
        gm=budget.backward(model,cost,adversarial)
        logged.update({'pred_'+k:float(v.detach()) for k,v in losses.items()})
        logged.update({'pred_amp_'+k:v for k,v in dm.items()})
        logged.update(pred_amp_loss=float(adversarial.detach()),pred_amp_clips=len(ids),**{'pred_'+k:v for k,v in gm.items()})
    if schedule!='legacy':logged.update({'schedule_'+k:int(v) for k,v in active.items()})
    params=[p for p in model.parameters() if p.requires_grad]
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    names=('out.linear.weight','plan_head.weight','root_residual_v23.weight','event_book_head.events.weight','root_state_correction.weight','joint_sparse_spatial.weight')
    gradients={n:float(p.grad.norm()) if p.grad is not None else 0. for n,p in model.named_parameters() if n in names}
    optimizer.step()
    model.last_training_motion=None
    return logged,float(norm),gradients

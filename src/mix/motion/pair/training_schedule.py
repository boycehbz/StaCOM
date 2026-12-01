VERSION='double_balanced_training_v26'

NAMES=('legacy','balanced','reduced_pred_probe','normal8_probe','complete8_v35')

def branches(step,name='balanced'):
    if step<0:raise ValueError('step must be nonnegative')
    if name=='legacy':
        return dict(supervised=step%2==0,gt_rollout=step%2==1,pred_rollout=True)
    if name=='balanced':
        return dict(supervised=True,gt_rollout=step%8==4,pred_rollout=True)
    if name=='reduced_pred_probe':
        # Experimental only: first short test worsened Pred contact metrics.
        return dict(supervised=True,gt_rollout=step%8==4,pred_rollout=step%2==1)
    if name=='normal8_probe':
        # Round3's auxiliary cadence: keep direct supervision each update.
        # Original Pred geometry/AMP every four; additional GT every eight.
        return dict(supervised=True,gt_rollout=step%8==2,pred_rollout=step%4==0)
    if name=='complete8_v35':
        # Restore 073 GT coverage, retain original Pred constraints, stagger
        # auxiliary branches. Integration stays at the explicit 8/1 budget.
        return dict(supervised=True,gt_rollout=step%4==2,pred_rollout=step%4==0)
    raise ValueError('Unknown training schedule: '+str(name))

def configure(model,cfg,name):
    branches(0,name)
    model.training_schedule_v26=name;cfg.training_schedule_v26=name

def description(name,sampling_steps=20,gradient_steps=3):
    branches(0,name)
    return dict(name=name,version=VERSION,sampling_steps=sampling_steps,gradient_steps=gradient_steps,
        supervised_interval=2 if name=='legacy' else 1,
        pred_rollout_interval=4 if name in ('normal8_probe','complete8_v35') else 2 if name=='reduced_pred_probe' else 1,
        gt_rollout_interval=2 if name=='legacy' else 4 if name=='complete8_v35' else 8,
        gt_rollout_replaces_supervised=name=='legacy',
        per_branch_loss_weights_unchanged=True,inverse_frequency_reweighting=False,
        inference_architecture_unchanged=True,validation_unchanged=True)

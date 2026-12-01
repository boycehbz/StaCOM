"""Raw, separate dataset/actor/hand validation without inference GT poses."""
import torch
from mix.motion.device import to_device
from mix.motion.pair.raw_validation import sample, metrics, summarize, validate_both
from mix.motion.checkpoint_io import inference
from model.motion import actor_view, observed_plans


@torch.no_grad()
def validate_omomo(model, cache, steps=20, limit=16):
    # Stable evenly spread held-out windows, never training or test examples.
    count = len(cache['pairs'])
    indices = torch.linspace(0, count-1, min(limit, count)).round().long().unique().tolist()
    outputs = {}
    for condition in ('pred', 'gt'):
        rows = []
        for index in indices:
            data = to_device(cache['pairs'][index])
            if condition == 'gt':
                data = dict(data, **{'conditioning_contact_'+k: data['contact_'+k]
                                    for k in ('points', 'normals', 'valid')})
            for actor in (0, 1):
                with model.observed_actor(actor):
                    motion = sample(model, inference(data), steps, 1000+index)
                    selected, observed = actor_view(motion, actor), actor_view(data, actor)
                    with observed_plans(model, actor):
                        row = metrics(model, selected, observed)[0]
                    # There is no ground-truth second person in OMOMO.
                    row['pair_penetration_m'] = dict(mean=0., p95=0., max=0., count=0)
                    row.update(actor=actor, source_id=cache['rows'][index]['source_id'],
                        window=index, inter_person_metrics_applicable=False)
                    rows.append(row)
        outputs[condition] = dict(actors=rows, summary=summarize(rows),
            selected_indices=indices, available_windows=count, selected_windows=len(indices),
            actual_observed_people_per_window=1, evaluated_slots=[0, 1],
            contact_kind=condition, raw_before_solver=True, inference_gt_supplied=False)
    score = max(outputs[k]['summary']['selection_score'] for k in outputs)
    return dict(pred=outputs['pred'], gt=outputs['gt'], selection_score=score,
                quality_approved=all(outputs[k]['summary']['quality_approved'] for k in outputs))


def validate(model, core, omomo, steps=20, omomo_limit=16):
    with model.observed_actor(None):
        core_result = validate_both(model, core, steps)
    omomo_result = validate_omomo(model, omomo, steps, omomo_limit)
    return dict(core4d=core_result, omomo=omomo_result,
        summary=dict(selection_score=max(core_result['summary']['selection_score'], omomo_result['selection_score']),
            quality_approved=core_result['summary']['quality_approved'] and omomo_result['quality_approved']))

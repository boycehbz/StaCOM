"""Regression checks for unknown actors, actor rotation, and release masking."""
import unittest
import torch
from mix.touch.losses import mixed_losses, release_terms
from mix.touch.dataset import BalancedSourceSampler, fixed_targets


class MixedContactTests(unittest.TestCase):
    def batch(self, actor=0):
        torch.manual_seed(2); b,t,n=1,12,16
        target=torch.zeros(b,t,2,2);target[:,2:8,actor]=1
        mask=torch.zeros(b,2);mask[:,actor]=1
        active=torch.zeros(b,2,2);active[:,actor]=1
        pair=torch.zeros(b,4,4);pair[:,actor*2,actor*2+1]=pair[:,actor*2+1,actor*2]=1
        batch=dict(contact_valid=target,actor_mask=mask,frame_valid=torch.ones(b,t),
            fixed_target=torch.randn(b,2,2,3)*.2,fixed_valid=active,
            valid_pos_weight=torch.ones(b,2,2),local_points=torch.randn(b,n,3)*.2,
            pair_target=torch.randn(b,4,4,3)*.2,pair_valid=pair,source=torch.ones(b,dtype=torch.long))
        output=dict(pred_contact_logits=torch.randn(b,t,2,2,requires_grad=True),
            pred_point_logits=torch.randn(b,2,2,n,requires_grad=True),
            fixed_local_point=torch.randn(b,2,2,3,requires_grad=True))
        return output,batch

    def test_unobserved_actor_no_target_gradient(self):
        for actor in (0,1):
            out,batch=self.batch(actor);terms,swaps=mixed_losses(out,batch)
            self.assertFalse(bool(swaps.any()));terms['total'].backward()
            for value in out.values():
                person_axis=2 if value.ndim==4 and value.shape[1]==12 else 1
                grad=value.grad.select(person_axis,1-actor)
                self.assertEqual(float(grad.abs().sum()),0.)
                self.assertGreater(float(value.grad.select(person_axis,actor).abs().sum()),0.)

    def test_ghost_labels_cannot_change_loss(self):
        out,batch=self.batch();before,_=mixed_losses(out,batch)
        batch['contact_valid'][:,:,1]=1
        batch['fixed_target'][:,1]=100
        batch['pair_target'][:,2:]=100
        batch['pair_target'][:,:,2:]=100
        after,_=mixed_losses(out,batch)
        torch.testing.assert_close(before['total'],after['total'])

    def test_release_matches_original_when_both_observed(self):
        from mix.touch.release_loss import loss
        torch.manual_seed(7)
        logits=torch.randn(2,18,2,2);y=(torch.rand_like(logits)>.5).float();valid=torch.ones(2,18)
        terms=release_terms(logits,y,valid[:,:,None,None].expand_as(y))
        actual=(terms['release_class']+.5*terms['boundary']+.25*terms['transition']+.1*terms['release_stable']+.25*terms['occupancy']+.25*terms['release']).mean()
        torch.testing.assert_close(actual,loss(logits,y,valid))

    def test_cycle_rotates_both_actors_without_omission(self):
        class Data: source_indices={0:list(range(4)),1:list(range(4,10))}
        sampler=BalancedSourceSampler(Data(),42);seen={i:[]for i in range(4,10)}
        for epoch in range(6):
            sampler.set_epoch(epoch);tokens=list(sampler)
            self.assertEqual(sum(i<4 for i,a in tokens),4)
            for i,actor in tokens:
                if i>=4:seen[i].append(actor)
        for slots in seen.values():
            self.assertEqual(len(slots),4)
            self.assertTrue(all(a!=b for a,b in zip(slots,slots[1:])))

    def test_padding_and_unknown_actor_release_zero_gradient(self):
        logits=torch.randn(1,12,2,2,requires_grad=True)
        y=torch.zeros_like(logits);y[:,2:7,0]=1
        mask=torch.zeros_like(logits);mask[:,:9,0]=1
        sum(v.sum()for v in release_terms(logits,y,mask).values()).backward()
        self.assertEqual(float(logits.grad[:,:,1].abs().sum()),0.)
        self.assertEqual(float(logits.grad[:,9:].abs().sum()),0.)


if __name__=='__main__':unittest.main()

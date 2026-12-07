"""Regression tests for the interventions and the automated matched analysis."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from nets.bevcar_voxel_adapter import prepare_bevcar_voxels
from dd2414.models.radar_rms import prepare_rms_voxels
from dd2414.models.metric_bev import ControlledProjection, project_teacher_depth
from radar_depth_study import report


class IdentityVox:
    Z, Y, X = (8, 8, 8)

    def Ref2Mem(self, xyz, *args, **kwargs):
        return xyz


class TestInterventions(unittest.TestCase):
    def test_rms_only_permuted_among_retained_real_points(self):
        points = torch.zeros(1, 21, 19)
        for i in range(20):
            points[0,i,:3] = torch.tensor([i//4+1, 1, 1])
            points[0,i,5:8] = torch.tensor([i, i*2, -i])
            points[0,i,[12,13,16,17]] = torch.arange(4,dtype=torch.float32)+i*4+10
        common = dict(grid=(8,8,8),max_points_per_voxel=3)
        f, loc, count, diag = prepare_rms_voxels(points, IdentityVox(), rms_mode='matched', **common)
        s, sloc, scount, _ = prepare_rms_voxels(points, IdentityVox(), rms_mode='shuffled', shuffle_seeds=[125], **common)
        z, _, _, _ = prepare_rms_voxels(points, IdentityVox(), rms_mode='zero', **common)
        legacy, _, _, _ = prepare_bevcar_voxels(points, IdentityVox(), **common)
        self.assertEqual(int(diag['truncated_points']), 5)
        for a,b in ((loc,sloc),(count,scount),(f[...,:7],s[...,:7]),(f[...,:7],legacy),(f[...,:7],z[...,:7])):
            torch.testing.assert_close(a,b)
        self.assertEqual(z[...,7:].count_nonzero(),0)
        tuples = lambda v: sorted(map(tuple,v[...,7:].reshape(-1,4).tolist()))
        self.assertEqual(tuples(f),tuples(s))
        self.assertFalse(torch.equal(f,s))

    def test_both_lifts_use_identical_xy_and_depth_range(self):
        features = torch.arange(16.).reshape(1,1,4,4).requires_grad_()
        xyz = torch.tensor([[[20.,40.,20.],[30.,60.,30.],[0.,0.,99.]]])
        eye = torch.eye(4)[None]
        head = torch.nn.Conv2d(1,80,1)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        v, _ = ControlledProjection(None,None)._project(features,eye,eye,3,1,1,xyz_camA=xyz)
        gated, geom = ControlledProjection(None,head,True)._project(features,eye,eye,3,1,1,xyz_camA=xyz)
        torch.testing.assert_close(v.flatten(),torch.tensor([9.,9.,0.]))
        torch.testing.assert_close(gated,v/80)
        c = tuple(torch.tensor(x) for x in ([1.,80.],[30.,30.],[2.,2.]))
        q = project_teacher_depth(torch.ones(1,1,4,4)*10,geom['grid'],geom['valid'],(4,4),calibration=c)
        self.assertGreater(q.flatten()[1],q.flatten()[0])
        self.assertEqual(q.flatten()[2],0)
        gated.sum().backward()
        self.assertGreater(head.weight.grad.abs().sum(),0)

    def test_report_waits_for_matched_complete_full_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence=Path(tmp)
            common=dict(initial_state_sha256='same',manifest_sha256='same',total_updates=25000,
                        distributed_training={'ranks':2},source_code_commit='commit')
            for arm, iou in [('matched-rms',.52),('zero-rms',.5)]:
                row=dict(samples=6019, update=25000, vehicle_iou=iou,precision=.6,recall=.55,f1=.57,
                         tp=10,fp=2,fn=2,tn=200)
                s=dict(status='complete',config=common,progress=dict(update=25000,validations={'final':row}))
                (evidence/f'{arm}-gt-only.json').write_text(json.dumps(s))
            report(evidence)
            data=json.loads((evidence/'analysis.json').read_text())
            self.assertEqual(len(data['comparisons']),1)
            self.assertAlmostEqual(data['comparisons']['Matched versus zero RMS']['vehicle_iou'],2.)

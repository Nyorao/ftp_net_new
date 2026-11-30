import random
import unittest
import torch
import numpy as np
from scripts.audit_prompt_accuracy import parse
from scripts.rare_class_recovery import Counts, choose_batch
from utils.rare_anatomical_order import restore_terminal_labels, restore_with_disc_anchor


class RecoveryTests(unittest.TestCase):
    def test_anatomy_mentions_and_legacy_canal(self):
        self.assertEqual(parse('vertebra T10, intervertebral disc T9/T10 with spinal canal.'),{8,19,10})
        self.assertEqual(parse('intervertebral disc T9/T10.'),{19})
        self.assertEqual(parse('vertebra T9 and the spinal canal located on the right side.'),{9,10})

    def test_reserved_slots_and_no_duplicates(self):
        pools={9:{'a':[0,1],'b':[2]},19:{'a':[0,1],'c':[3]}}
        rng=random.Random(42)
        for _ in range(200):
            ids=choose_batch(rng,pools,20)
            self.assertIn(ids[0],[0,1,2]); self.assertIn(ids[1],[0,1,3])
            self.assertEqual(len(ids),6);self.assertEqual(len(set(ids)),6)
            self.assertTrue(all(0<=i<20 for i in ids))

    def test_absent_slice_false_positive_counts(self):
        c=Counts()
        y=torch.tensor([[[[9,0],[19,0]]]])
        pred=torch.tensor([[[9,9],[18,0]]])
        logits=torch.nn.functional.one_hot(pred,20).permute(0,3,1,2).float()
        c.add(logits,y,'positive')
        c.add(logits,torch.zeros_like(y),'negative')
        r=c.report()['classes']
        self.assertEqual(r['9']['tp'],1);self.assertEqual(r['9']['fp'],3)
        self.assertAlmostEqual(r['9']['pooled_dice'],0.4)
        self.assertEqual(r['19']['recall'],0)

    def test_order_requires_ninth_component_and_anchors(self):
        p=np.zeros((224,224),dtype=np.uint8)
        for i in range(9):p[30:45,10+22*i:18+22*i]=min(i+1,8)
        q,d=restore_terminal_labels(p)
        self.assertTrue(np.any(q==9));self.assertEqual(len(d),1)
        for transformed in (p.T,p[:,::-1],p[::-1]):
            q,_=restore_terminal_labels(transformed)
            self.assertEqual(np.sum(q==9),120)
        p[p==1]=0
        # A partial field can still be anchored using 2,3,4,5.
        self.assertTrue(np.any(restore_terminal_labels(p)[0]==9))
        p[p==2]=0;p[p==3]=0
        self.assertTrue(np.array_equal(restore_terminal_labels(p)[0],p))

    def test_order_does_not_invent_ninth_component(self):
        p=np.zeros((224,224),dtype=np.uint8)
        for i in range(8):p[30:45,10+22*i:18+22*i]=i+1
        self.assertTrue(np.array_equal(restore_terminal_labels(p)[0],p))

    def test_disc_anchor_splits_only_superior_existing_bone(self):
        p=np.zeros((224,224),dtype=np.uint8)
        for i in range(9):p[40:70,10+20*i:15+20*i]=min(i+11,18)
        p[40:70,156:169]=8
        p[40:70,176:190]=8
        q,_=restore_with_disc_anchor(p)
        self.assertTrue(np.all(q[40:70,156:169]==8))
        self.assertTrue(np.all(q[40:70,176:190]==9))
        self.assertTrue(np.array_equal(p>0,q>0))
        self.assertTrue(np.array_equal(restore_with_disc_anchor(p.T)[0],q.T))


if __name__=='__main__':unittest.main()

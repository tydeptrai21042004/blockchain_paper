import unittest
from dataclasses import replace
from fractions import Fraction as F
from pareto_dps.campaign import synthetic
from pareto_dps.dps import solve_pareto_dps, reconstruct_dps_policy, evaluate_dps_fault
from pareto_dps.security_audit import audit_policy, routing_validation
from pareto_dps.round_budget import route_first_disagreement
from pareto_dps.exhaustive_oracle import exhaustive_cost_depth
from pareto_dps.budget_dps import solve_budget
from ckb_bench.measure import proof,verify_proof

class SecurityRegression(unittest.TestCase):
    def test_routing_all(self):
        rows=routing_validation();self.assertEqual(sum(r['cases'] for r in rows if r['length']==12),1562)
    def test_invalid_routing(self):
        for cuts,ag in [((),{0:True,4:False}),((2,),{0:True,4:False}),((2,),{0:True,2:1,4:False}),((0,),{0:True,4:False}),((3,2),{0:True,2:True,3:True,4:False})]:
            with self.assertRaises(ValueError):route_first_disagreement(0,4,cuts,ag)
    def test_invalid_proofs(self):
        l,s,r=proof((1,4));self.assertTrue(verify_proof(l,s,r,(1,4)))
        for a,b,c,d in [({}, {1:r},r,None),(l,s,r,(1,)),(l,{**s,31:bytes(32)},r,None),(l,{k:v for k,v in s.items() if k!=next(iter(s))},r,None),(l,s,bytes(32),None),({**l,32:bytes(32)},s,r,None),(l,{**s,next(iter(s)):b'x'},r,None)]:
            self.assertFalse(verify_proof(a,b,c,d))
    def test_policy_consistency(self):
        inst=synthetic(6,1,span=1,arity=3);x=solve_pareto_dps(inst).selected;p=reconstruct_dps_policy(x)
        self.assertEqual(audit_policy(inst,p,label=x)['W'],x.worst_exact)
        bad=dict(p);bad[0,6]=replace(p[0,6],cuts=())
        with self.assertRaises(ValueError):evaluate_dps_fault(inst,bad,0)
        with self.assertRaises(ValueError):audit_policy(inst,bad)
        with self.assertRaises(ValueError):audit_policy(inst,p,budget=x.worst_exact-1)
        with self.assertRaises(ValueError):audit_policy(inst,p,round_cap=0)
        bad=dict(p);bad.pop(next(k for k in bad if k!=(0,6)))
        with self.assertRaises(ValueError):audit_policy(inst,bad)
    def test_budget_oracle(self):
        for seed in range(3):
            inst=synthetic(5,seed,arity=3,variable=True);w=[0,1,2,3,0];triples=exhaustive_cost_depth(inst,w)
            for cap in range(5):
                for b in {F(0)}|{x[0] for x in triples}:
                    e=min((e for W,e,d in triples if W<=b and d<=cap),default=None);z=solve_budget(inst,b,w,cap)
                    self.assertEqual(e,None if z is None else z.mass_exact)
                    if z:audit_policy(inst,reconstruct_dps_policy(z),w,label=z,budget=b,round_cap=cap)

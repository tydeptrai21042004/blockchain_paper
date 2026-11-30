import unittest,itertools,tempfile,json
from fractions import Fraction as F
from pathlib import Path
from pareto_dps.campaign import synthetic,verify,restrict,constant_instance,choose
from pareto_dps.dps import solve_pareto_dps as solve,solve_scalar_dps,VerificationInstance,TerminalActionSpec as T,QueryActionSpec as Q,reconstruct_dps_policy
from pareto_dps.robust_dps import evaluate,reprice
from pareto_dps.budget_dps import solve_budget
from pareto_dps.round_budget import solve_round_budget,route_first_disagreement
from pareto_dps.recent_baselines import atomic_policy,bruno_budget_policy
from ckb_bench.measure import proof,verify_proof,batch_source

class TestMath(unittest.TestCase):
    def test_exactness(self):
        for n in range(3,7):
            for seed in range(5):verify(synthetic(n,seed,arity=3,variable=True),[i%3 for i in range(n)])
    def test_zero_prior_zero_query(self):verify(synthetic(5,3,q=0,arity=3),[0,0,1,0,0])
    def test_slack(self):
        inst=VerificationInstance(3,{(0,1):(T('a',10),),(1,2):(T('a',1),),(2,3):(T('a',8),),(1,3):(T('a',7),)},lambda i,j:(Q('root',(1,),1),) if (i,j)==(0,3) else (Q('right',(2,),1),) if (i,j)==(1,3) else ())
        r=solve(inst).selected;s=solve_scalar_dps(inst).selected;self.assertEqual((r.worst_exact,r.mass_exact),(11,8));self.assertEqual((s.worst_exact,s.mass_exact),(11,9))
    def test_budget_depth(self):
        inst=synthetic(6,7,arity=3);r=solve(inst)
        for d in range(6):
            z=solve_round_budget(inst,d)
            if z is None:continue
            b=solve_budget(inst,z.worst_exact,round_cap=d);self.assertEqual(b.mass_exact,z.mass_exact)
        self.assertIsNone(solve_budget(inst,0))
    def test_frontier_bound(self):
        inst=synthetic(8,2);r=solve(inst);M=len({a.cost for aa in inst.terminal_actions.values() for a in aa});self.assertLessEqual(len(r.root_frontier),inst.n*M)
    def test_binary_dominance(self):
        inst=synthetic(7,4,arity=4);b=solve(restrict(inst,arity=2));m=solve(inst);self.assertEqual({(x.worst_exact,x.mass_exact) for x in b.root_frontier},{(x.worst_exact,x.mass_exact) for x in m.root_frontier})
    def test_baselines_matched(self):
        inst=synthetic(7,4,arity=4,variable=True);r=solve(inst)
        for method in ('odt_greedy_2026','bold_bisection_2024','tao_fixed_partition_2026'):
            p=atomic_policy(inst,method=method,arity=4);w,e,d=evaluate(inst,p);self.assertLessEqual(choose(r,w).mass_exact,e)
        ci=constant_instance(inst);p=bruno_budget_policy(ci);w,e,d=evaluate(ci,p);self.assertLessEqual(choose(solve(ci),w).mass_exact,e)
    def test_reprice(self):
        inst=synthetic(5,2);r=solve(inst);alt=reprice(inst,lambda *_:F(11,10));self.assertEqual(evaluate(alt,reconstruct_dps_policy(r.selected))[0],r.selected.worst_exact*F(11,10))
    def test_routing(self):
        for bits in itertools.product((False,True),repeat=3):
            ag=dict(enumerate((True,)+bits+(False,)));l,r=route_first_disagreement(0,4,(1,2,3),ag);self.assertTrue(ag[l]);self.assertFalse(ag[r])
    def test_all_proofs(self):
        for m in (1,2,3):
            for c in itertools.combinations(range(1,12),m):
                l,s,r=proof(c);self.assertTrue(verify_proof(l,s,r));k=next(iter(l));l[k]=bytes(32);self.assertFalse(verify_proof(l,s,r))
    def test_integer_export(self):
        import torch
        from torch import nn
        from benchmarks.public_data import quantize_layers,integer_batch
        from ckb_bench import generate_lenet_vectors as v
        torch.manual_seed(42);torch.set_num_threads(2)
        params=quantize_layers([nn.Conv2d(1,6,5),nn.Conv2d(6,16,5),nn.Linear(400,120),nn.Linear(120,84),nn.Linear(84,10)])
        x=torch.randint(0,129,(1,1,32,32));expected=integer_batch(x,params).flatten().to(torch.int64).tolist()
        for i,p in enumerate(params,1):setattr(v,f'W{i}',p['weight']);setattr(v,f'B{i}',p['bias'])
        v.SHIFTS=[p['shift'] for p in params];v.INPUT=x.flatten().tolist();self.assertEqual(v.build_states()[-1],expected);self.assertIn('pub const SHIFTS',v.render_rust())

if __name__=='__main__':unittest.main()

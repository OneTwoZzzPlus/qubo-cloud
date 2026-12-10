#!/usr/bin/env python3
"""QA for corpus, reference scoring, process protocol and diagnostics."""
import json, tempfile, unittest, sys
from pathlib import Path
import generate_datasets as gen
import test as bench

ROOT=Path(__file__).resolve().parents[1]

class SuiteTests(unittest.TestCase):
    def test_dataset_certificates_and_reproducibility(self):
        cases=gen.verify(ROOT/'datasets')
        self.assertEqual(len(cases),58)
        with tempfile.TemporaryDirectory() as tmp:
            other=Path(tmp);gen.generate(other);gen.verify(other)
            for p in (ROOT/'datasets').rglob('*.json'):
                self.assertEqual(p.read_bytes(),(other/p.relative_to(ROOT/'datasets')).read_bytes(),str(p))

    def test_selection(self):
        for suite,n in [('cloud',3),('quick',9),('train',24),('holdout',21),('edges',16),('all',61)]:
            self.assertEqual(len(bench.load_cases(ROOT/'datasets',ROOT/'cloud',suite)),n)
        self.assertEqual(len(bench.load_cases(ROOT/'datasets',ROOT/'cloud','all',['scale'])),2)

    def test_median_and_missing(self):
        def row(costs):return dict(seed=1,best_at=dict(zip(bench.NAMES[2:],costs)))
        # Median Q across 3 repeats is 0, 50, 50; weighted score 37.5.
        rs=[row([None,None,None]),row([None,100,100]),row([100,50,50])]
        self.assertAlmostEqual(bench.seed_scores(rs,100,10)[1],37.5)
        self.assertEqual(bench.seed_scores(rs,100,3),{})
        self.assertEqual(bench.quality(100,None),0)
        self.assertEqual(bench.quality(100,0),100)

    def test_equal_instance_weight(self):
        def row(seed,c):return dict(seed=seed,repeat=0,final_best=c,best_at={k:c for k in bench.NAMES},first_feasible_s=.1 if c is not None else None,
            timed_out=False,return_code=0,launch_error=None,invalid_candidates=0,output_limit=None,profile=None)
        raw=dict(configuration=dict(solvers={'A':{},'B':{}},baseline_id='A',time_limit_s=10,n=2,m=1,repeats=1),
            cases=[dict(id='x',split='train',reference=100),dict(id='y',split='train',reference=100000)],
            results={'x':{'A':[row(1,100),row(2,100)],'B':[row(1,50),row(2,50)]},
                     'y':{'A':[row(1,100000),row(2,100000)],'B':[row(1,None),row(2,100000)]}})
        s=bench.summarize(raw);self.assertAlmostEqual(s['splits']['train']['B']['delta'],(100*100/150-50-25)/2)
        self.assertEqual(s['splits']['train']['B']['valid'],3)
        self.assertAlmostEqual(bench.summarize(raw,'B')['splits']['train']['A']['delta'],-s['splits']['train']['B']['delta'])
        raw['configuration']['profile_mode']=True;self.assertIsNone(bench.summarize(raw)['splits']['train']['B']['delta'])

class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)/'solver.py'
        self.case=bench.load_cases(ROOT/'datasets',ROOT/'cloud','edges',['single'])[0]
        path=Path(self.case['path']);self.data=path.read_bytes();self.inst=bench.read_json(path)

    def run_code(self,code,limit=8):
        self.p.write_text('import json,sys,time\njson.load(sys.stdin)\n'+code)
        return bench.run_one('fixture',self.p,self.case,self.data,self.inst,123,0,None,limit,False,False,0)

    def test_valid_invalid_and_stderr(self):
        r=self.run_code('print("not json",flush=True)\nprint(\'{"placement":{"s0":"n0","s0":"n0"}}\',flush=True)\nprint(\'{"placement":{"s0":"n0"}}\',flush=True)\nprint("diagnostic",file=sys.stderr)')
        self.assertEqual(r['final_best'],10);self.assertEqual(r['invalid_candidates'],2);self.assertEqual(r['valid_candidates'],1);self.assertIn('diagnostic',r['stderr_tail']);self.assertIsNone(r['best_at']['Q10'])

    def test_timeout_preserves_valid(self):
        r=self.run_code('print(\'{"placement":{"s0":"n0"}}\',flush=True)\ntime.sleep(10)\nprint("bad",flush=True)',limit=4)
        self.assertTrue(r['timed_out']);self.assertEqual(r['final_best'],10);self.assertEqual(r['invalid_candidates'],0)

    def test_line_count_cap(self):
        r=self.run_code('for _ in range(257):print(\'{"placement":{"s0":"n0"}}\')')
        self.assertEqual(r['valid_candidates'],256);self.assertEqual(r['output_limit'],'lines')

    def test_long_line_cap(self):
        r=self.run_code('print(" "*131072)\nprint(\'{"placement":{"s0":"n0"}}\')')
        self.assertIsNone(r['final_best']);self.assertEqual(r['output_limit'],'line_bytes')

    def test_total_byte_cap(self):
        r=self.run_code('line=\'{"placement":{"s0":"n0"}}\'\nfor _ in range(25):print(line.ljust(99999))')
        self.assertEqual(r['output_limit'],'bytes');self.assertEqual(r['valid_candidates'],20)

    def test_dev_record(self):
        r=self.run_code('print(\'{"placement":{"s0":"n0"}}\')\nprint(\'QUBO_PROFILE {"example":1}\',file=sys.stderr)')
        self.assertEqual(r['profile'],{'example':1});self.assertEqual(r['valid_candidates'],1)

if __name__=='__main__':unittest.main(verbosity=2)

"""Numerical regression tests against December 26, 2026 Dressage Score Notebook."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from dressage_model import (
    HierarchicalScoreModel, ModelParameters, tests, win_crossing,
)

class TestHierarchicalModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=HierarchicalScoreModel('FEI Prix St Georges',ModelParameters())

    def test_precomputed_brilliance_inputs(self):
        self.assertEqual(len(tests()),23)
        self.assertEqual(self.model.test_data['movement_count'],26)
        self.assertEqual(self.model.test_data['total_weight'],32)
        self.assertAlmostEqual(self.model.test_data['B'],.9375,places=12)
        for row in tests().values():
            w=sum(m['weight'] for m in row['movements'])
            self.assertEqual(w,row['total_weight'])
            self.assertAlmostEqual(sum(m['weight']*m['brilliance'] for m in row['movements'])/w,row['B'])

    def test_pmf_normalization(self):
        for g in [6.,7.,8.]:
            for t in [-1.,0.,.5,1.]:
                v=self.model.pmf_score(g,t)
                self.assertAlmostEqual(v.sum(),1,places=11)
                self.assertGreaterEqual(min(v),0)
            population=self.model.population_score_pmf(g)
            self.assertAlmostEqual(population.sum(),1,places=11)

    def test_reference_thresholds(self):
        # Reference: Training_Thresholds.csv from the latest Dressage Score Notebook.
        expected={(6.,60.,.5):.132169770661,
                  (6.,63.,.5):.443598070904,
                  (6.,70.,.5):1.133821617528,
                  (6.,60.,.9):.209754963257,
                  (7.,63.,.5):-.137297113285,
                  (8.,70.,.9):.047962465287}
        for (g,score,chance),val in expected.items():
            self.assertAlmostEqual(self.model.required_training(g,score,chance),val,delta=5e-5)

    def test_win_crossings_reference(self):
        # The notebook reported approximately .589, .698 and 1.170, 1.277.
        expected={(6.,7.,.5):.589,(6.,7.,.9):.698,
                  (7.,8.,.5):.589,(7.,8.,.9):.698,
                  (6.,8.,.5):1.170,(6.,8.,.9):1.277}
        for (lo,hi,p),ref in expected.items():
            got=win_crossing(self.model,lo,hi,p)
            self.assertAlmostEqual(got,ref,delta=.006)
            self.assertAlmostEqual(self.model.win_and_tie(lo,hi,got)[0],p,delta=1e-5)
        for d in [0,.5,.9,1.5]:
            w,t,l=self.model.win_and_tie(6.,7.,d)
            self.assertAlmostEqual(w+t+l,1.,places=11)

    def test_saved_curve_sample_points(self):
        # Calibrated_Wins.csv from Dressage Score Notebook, Dec 26 2026;
        # these verify conditioning on the horse-pair training DIFFERENCE,
        # rather than fixing t_higher=0.
        points = [
            (6.,7.,.5,.1477577993325722,.0465036548502291),
            (7.,8.,.7,.904376388138827,.0276011780332047),
            (6.,8.,1.1,.2012884971282537,.0564029030797713),
        ]
        for lo,hi,d,w_ref,t_ref in points:
            w,t,_=self.model.win_and_tie(lo,hi,d)
            self.assertAlmostEqual(w,w_ref,delta=1e-4)
            self.assertAlmostEqual(t,t_ref,delta=1e-4)

    def test_sigma_h_changes_conditional_pair_wins_and_population(self):
        alt=HierarchicalScoreModel(self.model.test,ModelParameters(sigma_h=.6))
        self.assertNotAlmostEqual(alt.win_and_tie(6.,7.,.6)[0],self.model.win_and_tie(6.,7.,.6)[0],places=9)
        self.assertGreater(np.max(np.abs(alt.population_score_pmf(6.)-self.model.population_score_pmf(6.))),1e-4)

    def test_population_quadrature_convergence(self):
        # The former 25-node population integration introduced visible
        # oscillations. 151-node quadrature should agree with 201 nodes.
        for name in ['FEI Prix St Georges', 'FEI Grand Prix Special']:
            model=HierarchicalScoreModel(name,ModelParameters())
            approx=model.population_score_pmf(7.,order=151)
            check=model.population_score_pmf(7.,order=201)
            self.assertLess(np.abs(approx-check).sum()/2,1e-8)
            self.assertAlmostEqual(approx.sum(),1.,places=10)

    def test_plots_render_with_precise_probabilities(self):
        from dressage_plots import plot_wins, plot_population, plot_thresholds
        import pandas as pd
        from dressage_model import MATCHUPS, wins_grid, win_crossing
        wins=pd.DataFrame(wins_grid(self.model,d_max=1.5,d_step=.1))
        crossings=pd.DataFrame([
            dict(lower_gait=lo,higher_gait=hi,probability=chance,
                 d=win_crossing(self.model,lo,hi,chance))
            for lo,hi in MATCHUPS for chance in (.5,.9)
        ])
        fixed=pd.DataFrame([
            dict(lower_gait=lo,higher_gait=hi,d=d,win=self.model.win_and_tie(lo,hi,d)[0])
            for lo,hi in ((6.,7.),(6.,8.)) for d in (.5,1.0)
        ])
        png=plot_wins(wins,crossings,self.model.test,self.model.test_data['B'],fixed_points=fixed)
        self.assertTrue(png.startswith(b'\x89PNG'))
        p={g:self.model.population_score_pmf(g) for g in (6.,7.,8.)}
        png2=plot_population(self.model.score_grid,p,self.model.test,self.model.test_data['B'])
        self.assertTrue(png2.startswith(b'\x89PNG'))
        from dressage_model import threshold_grid
        threshold_png=plot_thresholds(pd.DataFrame(threshold_grid(self.model)),
                                     self.model.test,self.model.test_data['B'])
        self.assertTrue(threshold_png.startswith(b'\x89PNG'))

    def test_fixed_training_advantage_reference_values(self):
        # Direct evaluations, not interpolations from the displayed line grid.
        expected = {(6.,7.,.5):.1477577993,
                    (6.,7.,1.):.999999417,
                    (6.,8.,.5):0.,
                    (6.,8.,1.):.021321909}
        for (lo,hi,d),value in expected.items():
            self.assertAlmostEqual(self.model.win_and_tie(lo,hi,d)[0],value,delta=1e-4)

    def test_negative_r_and_movement_residual(self):
        self.assertEqual(self.model.params.r,-.14)
        self.assertAlmostEqual(self.model.pmf_movement(6.,0.,0).sum(),1.,places=12)
        self.assertAlmostEqual(self.model.pmf_movement(7.,0.,1).sum(),1.,places=12)
        with self.assertRaises(ValueError):
            HierarchicalScoreModel(self.model.test,ModelParameters(x=.1,sigma_h=.36))

if __name__=='__main__':
    unittest.main()

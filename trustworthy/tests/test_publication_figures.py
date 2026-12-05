"""Publication figure checks using synthetic inputs, not research observations."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from trustworthy import publication_figures as pf


def matrix():
    c=np.array([[8,1,1],[2,5,3],[1,2,7]])
    return pd.DataFrame([dict(from_state=a,to_state=b,n_transitions=c[i,j],
                              row_total=c[i].sum(),probability=c[i,j]/c[i].sum())
                         for i,a in enumerate(pf.STATES) for j,b in enumerate(pf.STATES)])


class PublicationFiguresTests(unittest.TestCase):
    def test_markov(self):
        counts,p=pf.transition_counts(matrix())
        self.assertEqual(counts.sum(),30)
        hit=pf.first_hit(p)
        np.testing.assert_allclose(hit[0],[.1,.3])
        self.assertTrue((np.diff(hit,axis=0)>=0).all())
        self.assertTrue((hit<=1).all())

    def test_invalid_transition(self):
        m=matrix()
        m.loc[0,"probability"]=.3
        with self.assertRaises(ValueError):
            pf.transition_counts(m)
        with self.assertRaises(ValueError):
            pf.transition_counts(matrix().iloc[:-1])

    def test_direction_of_nutrient_edges(self):
        concepts=sorted({x for a,b,_ in pf.EDGES for x in (a,b)})
        m=pd.DataFrame(0.,index=concepts,columns=concepts)
        for i,(a,b,_) in enumerate(pf.EDGES):
            m.loc[a,b]=(i+1)/10
        np.testing.assert_allclose(pf.nutrient_values(m),np.arange(1,9)/10)

    def test_missing_artifacts(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with self.assertRaisesRegex(ValueError,"Missing required"):
                pf.build(root,root,root,root/"figures")
            self.assertFalse((root/"figures").exists())

    def test_study_area_and_network(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            source=out/"map_source.py"
            source.write_text('SENSOR_NODES = {"A": {"lat": 25.8, "lon": -80.2, "label": "A"}}\nraise RuntimeError("must not execute")\n',encoding="utf-8")
            g=pf.read_graph_locations(source)
            self.assertEqual(list(g.index),["A"])
            survey=pd.DataFrame({"site_name":["one","one","two"],"lat_dec":[25.8,25.8,25.9],
                                 "lon_dec":[-80.1,-80.1,-80.0],
                                 "sample_type":["Surface","Surface","Bottom"]})
            result=pf.study_area(g,survey,out)
            self.assertEqual(result["historical_surface_sites"],1)
            self.assertEqual(result["legacy_graph_nodes"],1)
            result=pf.study_area(g,None,out)
            self.assertEqual(result["historical_surface_sites"],0)
            for edges,name in ((pf.EDGES,"nutrient"),(pf.PHYSICAL_EDGES,"physical")):
                concepts=sorted({x for a,b,_ in edges for x in (a,b)})
                m=pd.DataFrame(0.,index=concepts,columns=concepts)
                for i,(a,b,_) in enumerate(edges):
                    m.loc[a,b]=(-1)**i*.3
                values=pf.fcm_network(m,edges,out,name,"Synthetic FCM")
                self.assertEqual(len(values),len(edges))
                self.assertEqual(values[1]["weight"],-.3)
                for ext in ("png","pdf","svg"):
                    self.assertGreater((out/f"{name}.{ext}").stat().st_size,100)

    def test_full_render(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); out=root/"out"; out.mkdir()
            pf.pathways(out)
            pf.transitions(matrix(),out)
            km=pd.DataFrame([dict(scope="pooled",threshold_mgL=th,duration_days=d,
                                  n_at_risk=r,n_recoveries=rec,n_censored=c,
                                  survival_probability=s)
                             for th in (2,4)
                             for d,r,rec,c,s in [(1,4,1,1,.75),(2,2,1,1,.375)]])
            pf.survival(km,out)
            rows=[]
            for i,m in enumerate(pf.MODELS):
                for day in range(1,4):
                    if day==3 and i==0:
                        continue
                    rows.append(dict(node="synthetic",issue_date=f"2025-01-0{day}",
                                     target_date=f"2025-01-{day+7:02d}",horizon_days=7,
                                     model=m,actual_hours_lt4=3,predicted_hours_lt4=i+3))
            p=pd.DataFrame(rows)
            result=pf.exposure(p[p.model.isin(pf.MODELS[:2])],
                               p[p.model.isin(pf.MODELS[2:])],out)
            self.assertEqual(result["n_cases"],2)
            self.assertEqual(result["rmse_hours"]["persistence"],3)
            warning=pd.DataFrame([dict(model=m,horizon_days=h,cost_ratio=c,n_issue_days=20,
                                        evaluable_onsets=5,det_credited=c/10,alerts100=c*5)
                                   for m in ("do_history","clim_state") for h in (1,3)
                                   for c in (2,5,10)])
            pf.warning(warning,out)
            brier=pd.DataFrame([dict(reference="clim_state",model=m,horizon_days=h,
                                     brier_reference_minus_model=.01,lo=-.01,hi=.02)
                                for m in ("markov","do_history","environmental")
                                for h in (1,3,7)])
            pf.brier(brier,out)
            for name in ("environmental_pathways","transition_matrix","markov_first_hit",
                         "episode_survival","exposure_forecast","warning_tradeoff","brier_skill"):
                for ext in ("png","pdf","svg"):
                    self.assertGreater((out/f"{name}.{ext}").stat().st_size,100)
            with self.assertRaises(ValueError):
                pf.warning(warning.iloc[:-1],out)


if __name__=="__main__":
    unittest.main()

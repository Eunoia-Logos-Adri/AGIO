import math,unittest,random
from resumen import resumen_propuestas
class TestResumen(unittest.TestCase):
    def test_cancel(self):
        r=resumen_propuestas(100,[50,200]);self.assertAlmostEqual(r["geometrica"],100)
        self.assertTrue(r["opuestas"]);self.assertAlmostEqual(math.exp(r["log_amplitud"]),4)
        q=resumen_propuestas(100,[100,100]);self.assertEqual(q["geometrica"],100)
        self.assertEqual(q["log_amplitud"],0);self.assertFalse(q["opuestas"])
    def test_none(self):
        self.assertIsNone(resumen_propuestas(1,[]))
    def test_bad(self):
        for r,v in [(0,[1]),(1,[0]),(1,[math.nan]),(1,[math.inf])]:
            with self.assertRaises(ValueError):resumen_propuestas(r,v)
    def test_500_cases(self):
        rng=random.Random(19)
        for _ in range(500):
            base=rng.uniform(1,100);vals=[rng.uniform(1,100) for _ in range(rng.randint(1,6))]
            z=resumen_propuestas(base,vals)
            self.assertAlmostEqual(z["geometrica"],math.prod(vals)**(1/len(vals)),places=10)
            self.assertEqual(z["suben"]+z["bajan"]+z["iguales"],len(vals))
            self.assertTrue(math.isclose(math.exp(z["log_amplitud"]),max(vals)/min(vals),rel_tol=1e-12))
if __name__=="__main__":unittest.main()

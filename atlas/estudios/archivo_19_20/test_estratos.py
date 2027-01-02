import unittest,random
from estratos import contar_estratos
class TestEstratos(unittest.TestCase):
    def test_missing_comparison(self):
        r=contar_estratos([("A",True,True),("A",True,False),("B",False,True)])
        self.assertFalse(r["A"]["ambos_estados"]);self.assertEqual(r["A"]["n_no_expuesto"],0)
        self.assertFalse(r["B"]["ambos_estados"])
    def test_present(self):
        r=contar_estratos([("A",True,True),("A",False,False)])
        self.assertTrue(r["A"]["ambos_estados"]);self.assertEqual(r["A"]["positivos_expuesto"],1)
    def test_invalid(self):
        with self.assertRaises(ValueError):contar_estratos([("A",None,True)])
        with self.assertRaises(ValueError):contar_estratos([("A",True,1)])
    def test_500_cases(self):
        rng=random.Random(20)
        for _ in range(500):
            rows=[(rng.randrange(4),rng.choice([True,False]),rng.choice([True,False])) for _ in range(rng.randrange(30))]
            r=contar_estratos(rows)
            for k,c in r.items():
                a=[o for g,e,o in rows if g==k and e]
                b=[o for g,e,o in rows if g==k and not e]
                self.assertEqual((c["n_expuesto"],c["positivos_expuesto"],c["n_no_expuesto"],c["positivos_no_expuesto"],c["ambos_estados"]),(len(a),sum(a),len(b),sum(b),bool(a and b)))
if __name__=="__main__":unittest.main()

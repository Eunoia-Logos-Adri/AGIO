import unittest,random
from panel import contraste_grupos
class TestPanel(unittest.TestCase):
    def test_group_disagreement(self):
        r=contraste_grupos({"a":3,"b":1},{"a":2,"b":2},{"a":"interno","b":"externo"})
        self.assertEqual(r,{"interno":{"sube":0,"baja":1,"igual":0},"externo":{"sube":1,"baja":0,"igual":0}})
    def test_invalid(self):
        for a,b,g in [({"a":1},{"b":1},{"a":0}),({"a":1},{"a":float("inf")},{"a":0})]:
            with self.assertRaises(ValueError):contraste_grupos(a,b,g)
    def test_500_cases(self):
        rng=random.Random(20)
        for _ in range(500):
            a={i:rng.randint(0,9) for i in range(10)}
            b={i:rng.randint(0,9) for i in reversed(range(10))}
            g={i:i%2 for i in range(10)}
            r=contraste_grupos(a,b,g)
            for k in (0,1):
                ids=[i for i in a if g[i]==k]
                self.assertEqual(r[k],{"sube":sum(b[i]>a[i] for i in ids),"baja":sum(b[i]<a[i] for i in ids),"igual":sum(b[i]==a[i] for i in ids)})
if __name__=="__main__":unittest.main()

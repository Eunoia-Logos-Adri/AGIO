import random
import unittest
from intervalos import tiempos_intervalos

class TestIntervalos(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(tiempos_intervalos([(0,10),(5,15)]),(20,15,5))
        self.assertEqual(tiempos_intervalos([(0,10),(10,15)]),(15,15,0))
        self.assertEqual(tiempos_intervalos([(0,10),(2,5),(2,5)]),(16,10,6))
        self.assertEqual(tiempos_intervalos([]),(0,0,0))
    def test_invalid(self):
        for v in [[(3,2)],[(1,float("inf"))],[(float("nan"),1)]]:
            with self.assertRaises(ValueError):tiempos_intervalos(v)
    def test_500_cases(self):
        rng=random.Random(19)
        for _ in range(500):
            pairs=[tuple(sorted(rng.sample(range(21),2))) for _ in range(rng.randrange(20))]
            count=sum(b-a for a,b in pairs)
            covered=len({i for a,b in pairs for i in range(a,b)})
            self.assertEqual(tiempos_intervalos(pairs),(count,covered,count-covered))

if __name__=="__main__":
    unittest.main()

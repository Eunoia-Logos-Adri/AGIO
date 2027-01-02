import random
import unittest
from fractions import Fraction
from instrumentos import caben_unidades, clasificar_decision


class TestInstrumentos(unittest.TestCase):
    def test_fraction_reserve(self):
        self.assertEqual(caben_unidades(100, 10, 10), 8)
        self.assertEqual(caben_unidades(100, 10, 0), 9)
        self.assertEqual(caben_unidades(10, 3, 8), 0)
        self.assertIsNone(caben_unidades(8, 3, 8))
        self.assertEqual(caben_unidades("0.3", "0.1", "0.1", 1), 1)
    def test_invalid_budget(self):
        for args in [(10,0,1), (10,-1,1), (-1,1,1), (10,1,-1), (10,1,1,2), (10,float("nan"),1)]:
            with self.assertRaises((ValueError, ZeroDivisionError)):
                caben_unidades(*args)
    def test_500_cases(self):
        rng=random.Random(18)
        for _ in range(500):
            m=rng.randrange(0,100);c=rng.randrange(1,20);r=rng.randrange(0,100);f=Fraction(rng.randrange(11),10)
            valid=[n for n in range(101) if n*c<=f*m and m-n*c>r]
            self.assertEqual(caben_unidades(m,c,r,str(f)),max(valid) if valid else None)
    def test_two_axes(self):
        for n in (0,1,3):
            for before,after,expected in [(5,5,"MANTENER"),(5,6,"SUBIR"),(5,4,"BAJAR")]:
                self.assertEqual(clasificar_decision(before,after,n),(expected,"CON_PROPUESTAS" if n else "SIN_PROPUESTAS"))
    def test_invalid_decision(self):
        for a,b,n in [(1,2,-1),(1,2,1.2),(1,float("inf"),1),(float("nan"),1,1)]:
            with self.assertRaises(ValueError):clasificar_decision(a,b,n)


if __name__=="__main__":
    unittest.main()

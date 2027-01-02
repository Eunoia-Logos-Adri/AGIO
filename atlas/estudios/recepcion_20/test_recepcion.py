import unittest
from recepcion import auditar

class TestRecepcion(unittest.TestCase):
    def test_three_stages(self):
        r=auditar([(1,["A","B","C"])],[(2,"A",1),(3,"B",1)],[(4,"A",1,"INCONCLUSO")])
        self.assertEqual(r[1,"A"]["estado"],"CONSIDERACION_REGISTRADA")
        self.assertEqual(r[1,"A"]["consideraciones"],[(4,"INCONCLUSO")])
        self.assertEqual(r[1,"B"]["estado"],"LECTURA_REGISTRADA")
        self.assertEqual(r[1,"C"]["estado"],"SIN_LECTURA_REGISTRADA")
    def test_repeat(self):
        r=auditar([(1,["A"])],[(2,"A",1),(4,"A",1)],[(3,"A",1,"INCONCLUSO"),(5,"A",1,"USADA")])
        self.assertEqual(r[1,"A"]["lecturas"],[2,4])
        self.assertEqual(len(r[1,"A"]["consideraciones"]),2)
    def test_invalid(self):
        for p,l,c in [([(1,["A"])],[(2,"B",1)],[]), ([(2,["A"])],[(1,"A",2)],[]),
                       ([(1,["A"])],[],[(3,"A",1,"USADA")]),
                       ([(1,["A"])],[(4,"A",1)],[(3,"A",1,"USADA")]),
                       ([(1,["A","A"])],[],[]), ([(1,["A"]),(1,["B"])],[],[])]:
            with self.assertRaises(ValueError):auditar(p,l,c)
if __name__=="__main__":unittest.main()

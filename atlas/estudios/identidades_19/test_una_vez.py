import unittest
from una_vez import proyectar_una_vez

class TestUnaVez(unittest.TestCase):
    def test_duplicates(self):
        seen=[]
        def transform(x):
            seen.append(x)
            return len(x[1])
        out=proyectar_una_vez([("p1","a"),("p2","a"),("p3","b")],
                              iter([("a","uno"),("b","cuatro"),("c","no")]),
                              lambda x:x[0],transform)
        self.assertEqual(out,{"p1":3,"p2":3,"p3":6})
        self.assertEqual(len(seen),2)
    def test_context(self):
        out=proyectar_una_vez([(1,("a","v1")),(2,("a","v2"))],
                              [(("a","v1"),1),(("a","v2"),2)],lambda x:x[0],lambda x:x[1])
        self.assertEqual(out,{1:1,2:2})
    def test_ambiguity(self):
        cases=[([(1,"a"),(1,"a")],[("a",1)]),
               ([(1,"a")],[("a",1),("a",2)]),
               ([(1,"a")],[("b",1)])]
        for requests,records in cases:
            with self.assertRaises(ValueError):
                proyectar_una_vez(requests,records,lambda x:x[0],lambda x:x[1])
    def test_empty(self):
        self.assertEqual(proyectar_una_vez([],[],lambda x:x,lambda x:x),{})

if __name__=="__main__":
    unittest.main()

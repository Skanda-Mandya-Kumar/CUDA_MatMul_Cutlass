import unittest
from models.systolic import systolic
class Test(unittest.TestCase):
    def test_square(self): self.assertEqual(systolic([[1,2],[3,4]],[[5,6],[7,8]]),[[19,22],[43,50]])
    def test_rectangular(self): self.assertEqual(systolic([[1,2,3]],[[1,2],[3,4],[5,6]]),[[22,28]])

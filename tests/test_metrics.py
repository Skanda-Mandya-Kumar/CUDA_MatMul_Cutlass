import unittest
class Metrics(unittest.TestCase):
    def test_flops(self): self.assertEqual(2*2*3*4,48)
    def test_traffic(self): self.assertEqual(2*(2*4+4*3)+4*2*3,64)

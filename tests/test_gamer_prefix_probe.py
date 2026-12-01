import math
import unittest


class PrefixProbabilityTests(unittest.TestCase):
    def test_full_vocabulary_mass_is_not_renormalized_over_selected_keys(self):
        from scripts.training.gamer_prefix_probe import probabilities
        values={'W':1.,'Up':2.,'empty_first_group':3.}
        norm=math.log(sum(math.exp(x) for x in [1.,2.,3.,4.]))
        result=probabilities(values,norm)
        self.assertLess(sum(result.values()),1.)
        self.assertLess(result['W'],result['Up'])
        self.assertAlmostEqual(result['W'],math.exp(1.-norm))
        with self.assertRaises(ValueError):probabilities(values,0.)
        with self.assertRaises(ValueError):probabilities({'W':math.nan},4.)


if __name__=='__main__':unittest.main()

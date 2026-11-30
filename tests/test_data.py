"""A few checks that protect the main data assumptions."""
import unittest
from src.data import load_tables, validate_tables, load_customers, load_core_population
from src.features import FEATURES, EXCLUDED, make_xy


class TestTelcoData(unittest.TestCase):
    def test_source_keys(self):
        # The input tables must have the expected keys and row counts
        tables = load_tables()
        validate_tables(tables)
        self.assertEqual(len(tables['demographics']), 7043)
        self.assertEqual(len(tables['population']), 1671)

    def test_customer_population(self):
        # The join cannot duplicate customers or include Joined in the model
        df = load_customers()
        self.assertEqual(len(df), 7043)
        self.assertTrue(df['Customer ID'].is_unique)
        core = load_core_population()
        X, y = make_xy(core)
        self.assertEqual(len(core), 6589)
        self.assertEqual(int(y.sum()), 1869)
        self.assertEqual(len(X), len(y))
        self.assertFalse(set(FEATURES) & set(EXCLUDED))

    def test_none_categories(self):
        # 'None' is a valid category in the source files
        services = load_tables()['services']
        self.assertEqual(services['Offer'].eq('None').sum(), 3877)
        self.assertEqual(services['Internet Type'].eq('None').sum(), 1526)


if __name__ == '__main__':
    unittest.main()

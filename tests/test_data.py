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

    def test_every_column_has_a_decision(self):
        # a new column in the source files should force us to decide what to do with it
        columns = set(load_customers().columns)
        self.assertEqual(columns, set(FEATURES) | set(EXCLUDED))

    def test_derived_columns_really_are_derived(self):
        df = load_customers()
        self.assertTrue(df['Under 30'].eq(df['Age'].lt(30).map({True: 'Yes', False: 'No'})).all())
        self.assertTrue(df['Senior Citizen'].eq(df['Age'].ge(65).map({True: 'Yes', False: 'No'})).all())
        self.assertTrue(df['Dependents'].eq(df['Number of Dependents'].gt(0).map({True: 'Yes', False: 'No'})).all())
        revenue = (df['Total Charges'] - df['Total Refunds'] + df['Total Extra Data Charges']
                   + df['Total Long Distance Charges'])
        self.assertLess((revenue - df['Total Revenue']).abs().max(), 0.01)

    def test_none_categories(self):
        # 'None' is a valid category in the source files
        services = load_tables()['services']
        self.assertEqual(services['Offer'].eq('None').sum(), 3877)
        self.assertEqual(services['Internet Type'].eq('None').sum(), 1526)


if __name__ == '__main__':
    unittest.main()

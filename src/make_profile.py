"""Optional HTML profiling report (install requirements-profiling.txt first)."""
from src.data import ROOT, load_core_population


if __name__ == '__main__':
    # Keep automatic profiling separate from the main EDA notebook
    from data_profiling import ProfileReport

    df = load_core_population()
    output = ROOT / 'reports' / 'generated' / 'telco_profile.html'
    output.parent.mkdir(parents=True, exist_ok=True)
    ProfileReport(df, title='Telco Customer Churn', explorative=True).to_file(output)
    print('Report saved to:', output)

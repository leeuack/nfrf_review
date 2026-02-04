"""
Run All Analyses
=================
This script runs all analysis modules in the recommended order.

Analysis Modules:
1. analyze_data.py          - Basic descriptive statistics & visualizations
2. analysis_pca.py          - Principal Component Analysis
3. analysis_clustering.py   - K-means & Hierarchical clustering
4. analysis_statistical_tests.py - Effect sizes, Mann-Whitney, Bootstrap
5. analysis_predictive.py   - Logistic regression, ROC analysis
6. analysis_multivalue.py   - Platform/Engine/Style analysis
7. analysis_within_group.py - Within-group variation analysis
"""

import subprocess
import sys
from pathlib import Path

# List of analysis scripts in recommended order
scripts = [
    'analyze_data.py',           # Basic stats (figures 01-05)
    'analysis_pca.py',           # PCA (figures 06-09)
    'analysis_clustering.py',    # Clustering (figures 10-15)
    'analysis_statistical_tests.py',  # Stats tests (figures 16-19)
    'analysis_predictive.py',    # Predictive (figures 20-23)
    'analysis_multivalue.py',    # Multi-value (figures 24-25)
    'analysis_within_group.py',  # Within-group (figures 26-28)
]

def run_script(script_name):
    """Run a Python script and capture output."""
    print(f"\n{'='*70}")
    print(f"RUNNING: {script_name}")
    print('='*70)
    
    result = subprocess.run([sys.executable, script_name], 
                          capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"\nERROR: {script_name} failed with return code {result.returncode}")
        return False
    return True

def main():
    print("="*70)
    print("RUNNING ALL ANALYSES")
    print("="*70)
    
    # Clear output directory first
    output_dir = Path('analysis_output')
    if output_dir.exists():
        print(f"\nClearing {output_dir}...")
        for f in output_dir.iterdir():
            f.unlink()
    
    # Run each script
    success_count = 0
    for script in scripts:
        if Path(script).exists():
            if run_script(script):
                success_count += 1
        else:
            print(f"\nWARNING: {script} not found, skipping...")
    
    print("\n" + "="*70)
    print("ALL ANALYSES COMPLETE")
    print("="*70)
    print(f"\nSuccessfully ran {success_count}/{len(scripts)} scripts")
    
    # List generated files
    if output_dir.exists():
        files = sorted(output_dir.iterdir())
        print(f"\nGenerated {len(files)} files in {output_dir}/")

if __name__ == '__main__':
    main()

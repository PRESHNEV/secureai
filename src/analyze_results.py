"""
Script to analyze fraud detection results
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_results(results_path='outputs/fraud_risk_scored.csv'):
    """Analyze and visualize results"""
    
    df = pd.read_csv(results_path)
    
    print("=" * 60)
    print("RESULTS ANALYSIS")
    print("=" * 60)
    
    print(f"\nTotal transactions: {len(df):,}")
    
    if 'fraud_probability' in df.columns:
        print(f"\nRisk score statistics:")
        print(df['fraud_probability'].describe())
    
    if 'risk_category' in df.columns:
        print(f"\nRisk category distribution:")
        cat_dist = df['risk_category'].value_counts()
        for cat, count in cat_dist.items():
            pct = count / len(df) * 100
            print(f"  {cat:>12}: {count:>6,} ({pct:>5.2f}%)")
    
    print(f"\n\nHigh-risk transactions (probability >= 0.7):")
    if 'fraud_probability' in df.columns:
        high_risk = df[df['fraud_probability'] >= 0.7].sort_values('fraud_probability', ascending=False)
        cols = ['TransactionID', 'TransactionAmt', 'fraud_probability', 'risk_category']
        available = [c for c in cols if c in df.columns]
        print(high_risk[available].head(20).to_string(index=False))
    
    print(f"\n\nAverage transaction amount by risk category:")
    if 'risk_category' in df.columns:
        for cat in df['risk_category'].unique():
            avg_amt = df[df['risk_category'] == cat]['TransactionAmt'].mean()
            print(f"  {cat:>12}: ${avg_amt:>10,.2f}")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    if 'fraud_probability' in df.columns:
        axes[0, 0].hist(df['fraud_probability'], bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].set_xlabel('Fraud Probability')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('Fraud Probability Distribution')
    
    if 'risk_category' in df.columns:
        cat_dist.plot(kind='bar', ax=axes[0, 1])
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('Risk Category Distribution')
        axes[0, 1].tick_params(axis='x', rotation=45)
    
    if 'fraud_probability' in df.columns:
        axes[1, 0].scatter(df['fraud_probability'], df['TransactionAmt'], alpha=0.3, s=10)
        axes[1, 0].set_xlabel('Fraud Probability')
        axes[1, 0].set_ylabel('Transaction Amount ($)')
        axes[1, 0].set_title('Transaction Amount vs Fraud Probability')
        axes[1, 0].set_yscale('log')
    
    if 'risk_category' in df.columns:
        df.boxplot(column='TransactionAmt', by='risk_category', ax=axes[1, 1])
        axes[1, 1].set_ylabel('Transaction Amount ($)')
        axes[1, 1].set_title('Amount Distribution by Risk Category')
        axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('outputs/results_analysis.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualizations saved to outputs/results_analysis.png")
    plt.show()

if __name__ == "__main__":
    analyze_results()
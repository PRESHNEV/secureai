"""
Risk Score Transformation Module
Converts anomaly scores to 0-100 operational scale
"""

import numpy as np
import pandas as pd


class RiskScoreTransformer:
    """
    Transforms Isolation Forest anomaly scores to 0-100 risk scale
    """
    
    def __init__(self, config):
        """
        Parameters:
        -----------
        config : dict
            Scoring configuration with boundary percentiles
        """
        self.config = config
        self.boundaries = None
        self.score_min = None
        self.score_max = None
        
    def fit(self, anomaly_scores):
        """
        Learn boundaries from anomaly score distribution
        
        Parameters:
        -----------
        anomaly_scores : np.ndarray
            Raw anomaly scores from Isolation Forest
        """
        print("=" * 60)
        print("RISK SCORE CALIBRATION")
        print("=" * 60)
        
        self.score_min = anomaly_scores.min()
        self.score_max = anomaly_scores.max()
       
        critical_pct = self.config.get('critical_percentile', 1)
        high_pct = self.config.get('high_percentile', 5)
        medium_pct = self.config.get('medium_percentile', 20)
        
        self.boundaries = {
            'critical': np.percentile(anomaly_scores, critical_pct),
            'high': np.percentile(anomaly_scores, high_pct),
            'medium': np.percentile(anomaly_scores, medium_pct)
        }
        
        print(f"\nScore range: [{self.score_min:.4f}, {self.score_max:.4f}]")
        print(f"\nBoundaries:")
        print(f"  Critical (top {critical_pct}%): score ≤ {self.boundaries['critical']:.4f}")
        print(f"  High (top {high_pct}%): score ≤ {self.boundaries['high']:.4f}")
        print(f"  Medium (top {medium_pct}%): score ≤ {self.boundaries['medium']:.4f}")
        
       
        sep_crit_high = (self.boundaries['high'] - self.boundaries['critical']) / anomaly_scores.std()
        sep_high_med = (self.boundaries['medium'] - self.boundaries['high']) / anomaly_scores.std()
        
        print(f"\nBoundary separation:")
        print(f"  Critical-High: {sep_crit_high:.2f} std")
        print(f"  High-Medium: {sep_high_med:.2f} std")
        
        if sep_crit_high < 0.3:
            print("  ⚠ Warning: Critical/High separation may be weak")
        
        print("=" * 60)
        
        return self
    
    def transform(self, anomaly_scores):
        """
        Transform anomaly scores to 0-100 risk scale
        
        Parameters:
        -----------
        anomaly_scores : np.ndarray
            Raw anomaly scores
            
        Returns:
        --------
        np.ndarray : Risk scores in [0, 100]
        """
        if self.boundaries is None:
            raise ValueError("Transformer not fitted yet")
        
        risk_scores = np.zeros_like(anomaly_scores)
        
        for i, score in enumerate(anomaly_scores):
            if score <= self.boundaries['critical']:
              
                normalized = (self.boundaries['critical'] - score) / \
                            max(self.boundaries['critical'] - self.score_min, 1e-10)
                risk_scores[i] = 75 + normalized * 25
                
            elif score <= self.boundaries['high']:
                
                normalized = (self.boundaries['high'] - score) / \
                            max(self.boundaries['high'] - self.boundaries['critical'], 1e-10)
                risk_scores[i] = 50 + normalized * 25
                
            elif score <= self.boundaries['medium']:
                
                normalized = (self.boundaries['medium'] - score) / \
                            max(self.boundaries['medium'] - self.boundaries['high'], 1e-10)
                risk_scores[i] = 25 + normalized * 25
                
            else:
                normalized = (self.score_max - score) / \
                            max(self.score_max - self.boundaries['medium'], 1e-10)
                risk_scores[i] = normalized * 25
        
        risk_scores = np.clip(risk_scores, 0, 100)
        
        return risk_scores
    
    def get_category(self, risk_score):
        """Get categorical label for a risk score"""
        if risk_score >= 75:
            return 'Critical'
        elif risk_score >= 50:
            return 'High'
        elif risk_score >= 25:
            return 'Medium'
        else:
            return 'Low'
    
    def get_categories(self, risk_scores):
        """Get categorical labels for array of risk scores"""
        return np.array([self.get_category(s) for s in risk_scores])
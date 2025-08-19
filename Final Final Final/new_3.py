import pandas as pd
import numpy as np
import os
import sqlite3
import yaml
import logging
from datetime import datetime
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score
import pickle
import warnings
warnings.filterwarnings("ignore")

# Configuration
DEFAULT_CONFIG = {
    'db_path': 'spam_detection.db',
    'contamination': 0.15,
    'min_calls_for_training': 100,
    'thresholds': {'calls': 50, 'callees': 20, 'duration': 15, 'diversity': 0.8},
    'min_thresholds': {'calls': 15, 'callees': 10, 'duration': 25},
    'weights': {'high_callees': 0.25, 'high_volume': 0.25, 'short_calls': 0.30, 
               'ml_anomaly': 0.15, 'high_diversity': 0.05},
    'spam_threshold': 0.30,
    'history_limit': 30
}

class SpamDetector:
    def __init__(self, config_path=None):
        self.config = self._load_config(config_path)
        self._setup_logging()
        self._init_models()
        self.caller_history = {}
        self.performance_metrics = []
        
    def _load_config(self, config_path):
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return {**DEFAULT_CONFIG, **yaml.safe_load(f)}
        return DEFAULT_CONFIG
    
    def _setup_logging(self):
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        self.logger = logging.getLogger(__name__)
    
    def _init_models(self):
        self.scaler = StandardScaler()
        self.isolation_model = IsolationForest(
            contamination=self.config['contamination'], random_state=42)
        self.rf_model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    
    def _validate_data(self, df):
        """Data quality validation"""
        required_cols = ['caller_number', 'callee_number', 'duration', 'date']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        issues = []
        if df['duration'].min() < 0:
            issues.append("Negative durations found")
        if df.isnull().sum().sum() > 0:
            issues.append("Null values found")
        if len(df) < self.config['min_calls_for_training']:
            issues.append(f"Insufficient data: {len(df)} < {self.config['min_calls_for_training']}")
        
        if issues:
            self.logger.warning(f"Data quality issues: {', '.join(issues)}")
        return len(issues) == 0
    
    def load_data(self):
        """Load and validate data"""
        try:
            with sqlite3.connect(self.config['db_path']) as conn:
                df = pd.read_sql_query(
                    "SELECT caller_number, callee_number, duration, date "
                    "FROM call_logs ORDER BY date", conn)
            
            if not self._validate_data(df):
                return None
            
            self.logger.info(f"Loaded {len(df)} records")
            return df
        except Exception as e:
            self.logger.error(f"Database error: {e}")
            return None
    
    def extract_features(self, df):
        """Optimized feature extraction"""
        # Single-pass aggregation
        agg_funcs = {
            'callee_number': ['count', 'nunique'],
            'duration': ['mean', 'min', 'max', 'std']
        }
        
        daily = df.groupby(['caller_number', 'date']).agg(agg_funcs)
        daily.columns = ['total_calls', 'unique_callees', 'avg_duration', 
                        'min_duration', 'max_duration', 'std_duration']
        daily = daily.fillna(0).reset_index()
        
        # Derived features
        daily['calls_per_callee'] = daily['total_calls'] / daily['unique_callees'].clip(lower=1)
        daily['diversity_ratio'] = daily['unique_callees'] / daily['total_calls']
        
        # Caller-level features
        caller_stats = df.groupby('caller_number').agg({
            'callee_number': 'nunique', 'date': 'nunique'
        }).rename(columns={'callee_number': 'total_contacts', 'date': 'days_active'})
        
        return daily.merge(caller_stats, on='caller_number', how='left')
    
    def calculate_rules(self, feat):
        """Rule-based scoring"""
        thresholds = self.config['thresholds']
        rules = pd.DataFrame(index=feat.index)
        
        rules['high_callees'] = (feat['unique_callees'] >= thresholds['callees']).astype(float)
        rules['high_volume'] = (feat['total_calls'] >= thresholds['calls']).astype(float)
        rules['short_calls'] = ((feat['avg_duration'] < thresholds['duration']) & 
                               (feat['total_calls'] >= 2)).astype(float)
        rules['high_diversity'] = (feat['diversity_ratio'] >= thresholds['diversity']).astype(float)
        
        return rules
    
    def train_models(self, feat, rules):
        """Train ML models with performance monitoring"""
        X = feat.select_dtypes(include=[np.number])
        X_scaled = self.scaler.fit_transform(X)
        
        # Anomaly detection
        anomaly_scores = self.isolation_model.fit(X_scaled).decision_function(X_scaled)
        anomalies = (anomaly_scores < 0).astype(float)
        
        # Supervised learning with weak labels
        weak_labels = (rules.sum(axis=1) >= 2).astype(int)
        
        if len(np.unique(weak_labels)) > 1:
            cv_scores = cross_val_score(self.rf_model, X_scaled, weak_labels, cv=3, scoring='roc_auc')
            self.rf_model.fit(X_scaled, weak_labels)
            
            # Performance monitoring
            self.performance_metrics.append({
                'timestamp': datetime.now().isoformat(),
                'cv_auc_mean': cv_scores.mean(),
                'cv_auc_std': cv_scores.std(),
                'n_samples': len(X),
                'n_features': X.shape[1]
            })
            
            self.logger.info(f"Model CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        else:
            self.logger.warning("Single class detected - skipping RF training")
            
        return anomalies
    
    def update_thresholds(self, feat):
        """Dynamic threshold adjustment"""
        new_thresholds = {
            'calls': max(self.config['min_thresholds']['calls'], 
                        int(feat['total_calls'].quantile(0.90))),
            'callees': max(self.config['min_thresholds']['callees'], 
                          int(feat['unique_callees'].quantile(0.90))),
            'duration': min(30, max(self.config['min_thresholds']['duration'], 
                                   int(feat['avg_duration'].quantile(0.25))))
        }
        
        self.config['thresholds'].update(new_thresholds)
        self.logger.info(f"Updated thresholds: {new_thresholds}")
    
    def detect_drift(self):
        """Detect model performance drift"""
        if len(self.performance_metrics) < 3:
            return False
            
        recent_aucs = [m['cv_auc_mean'] for m in self.performance_metrics[-3:]]
        drift = np.std(recent_aucs) > 0.05 or recent_aucs[-1] < 0.7
        
        if drift:
            self.logger.warning("Performance drift detected!")
        return drift
    
    def detect_spam(self):
        """Main detection pipeline"""
        df = self.load_data()
        if df is None:
            return None
        
        feat = self.extract_features(df)
        self.update_thresholds(feat)
        
        rules = self.calculate_rules(feat)
        rules['ml_anomaly'] = self.train_models(feat, rules)
        
        # Weighted ensemble
        weights = self.config['weights']
        spam_scores = sum(rules[rule] * weight for rule, weight in weights.items() 
                         if rule in rules.columns)
        
        feat['spam_score'] = np.clip(spam_scores, 0, 1)
        feat['is_spam'] = feat['spam_score'] >= self.config['spam_threshold']
        
        # Update history
        self._update_history(feat)
        
        # Check for drift
        self.detect_drift()
        
        spam_count = feat['is_spam'].sum()
        self.logger.info(f"Detected {spam_count}/{len(feat)} spam patterns "
                        f"({spam_count/len(feat)*100:.1f}%)")
        
        return feat
    
    def _update_history(self, results):
        """Update caller history with memory management"""
        for _, row in results.iterrows():
            caller = row['caller_number']
            
            if caller not in self.caller_history:
                self.caller_history[caller] = {'scores': [], 'flags': []}
            
            history = self.caller_history[caller]
            history['scores'].append(float(row['spam_score']))
            history['flags'].append(bool(row['is_spam']))
            
            # Memory management
            limit = self.config['history_limit']
            if len(history['scores']) > limit:
                history['scores'] = history['scores'][-limit:]
                history['flags'] = history['flags'][-limit:]
    
    def get_caller_risk(self, caller_number):
        """Get caller risk assessment"""
        if caller_number not in self.caller_history:
            return None
        
        history = self.caller_history[caller_number]
        return {
            'avg_score': np.mean(history['scores']),
            'max_score': np.max(history['scores']),
            'spam_rate': np.mean(history['flags']),
            'trend': np.polyfit(range(len(history['scores'])), history['scores'], 1)[0]
        }
    
    def save_models(self, filepath='spam_models.pkl'):
        """Save models and state"""
        model_data = {
            'scaler': self.scaler,
            'isolation_model': self.isolation_model,
            'rf_model': self.rf_model,
            'config': self.config,
            'caller_history': self.caller_history,
            'performance_metrics': self.performance_metrics,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        self.logger.info(f"Models saved to {filepath}")
    
    def load_models(self, filepath='spam_models.pkl'):
        """Load models and state"""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            self.scaler = data['scaler']
            self.isolation_model = data['isolation_model']
            self.rf_model = data['rf_model']
            self.caller_history = data.get('caller_history', {})
            self.performance_metrics = data.get('performance_metrics', [])
            
            self.logger.info(f"Models loaded from {filepath}")
            return True
        except FileNotFoundError:
            self.logger.warning("No saved models found")
            return False

# Usage
if __name__ == "__main__":
    detector = SpamDetector()
    detector.load_models()
    
    results = detector.detect_spam()
    if results is not None:
        detector.save_models()
        
        # Sample analysis
        spam_callers = results[results['is_spam']]['caller_number'].unique()
        if len(spam_callers) > 0:
            sample_risk = detector.get_caller_risk(spam_callers[0])
            print(f"Sample risk analysis: {sample_risk}")
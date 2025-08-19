"""
Fixed SpamInference initialization with robust key handling and JSON serialization
"""

from __future__ import annotations
import pickle
import json
import time
from datetime import datetime, timedelta
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import hashlib

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted


def convert_numpy_types(obj):
    """Convert NumPy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class OptimizedSpamInference:
    def __init__(
        self,
        pkl_path: str = "spam_models.pkl",  # Try default name first
        *,
        history_path: Optional[str] = None,
        history_maxlen: int = 1000,
        warm_start_days: int = 20,
        sqlite_db: str = "spam_detection.db",
        enable_caching: bool = True,
        cache_size: int = 1000,
    ):
        # Load models with robust key handling
        try:
            with open(pkl_path, "rb") as f:
                m = pickle.load(f)
        except FileNotFoundError:
            # Try alternative pickle file names
            alternative_paths = [
                "research_spam_models.pkl",
                "spam_detection_models.pkl",
                "models.pkl"
            ]
            
            loaded = False
            for alt_path in alternative_paths:
                try:
                    print(f"🔍 Trying alternative path: {alt_path}")
                    with open(alt_path, "rb") as f:
                        m = pickle.load(f)
                    print(f"✅ Successfully loaded from {alt_path}")
                    loaded = True
                    break
                except FileNotFoundError:
                    continue
            
            if not loaded:
                raise FileNotFoundError(f"Could not find pickle file. Tried: {pkl_path}, {', '.join(alternative_paths)}")

        # Debug: Print available keys
        print(f"🔧 Available keys in pickle file: {list(m.keys())}")

        # Load models with flexible key handling
        self.scaler = m["scaler"]
        self.isolation = m["isolation_model"]
        self.rf_model = m["rf_model"]
        
        # Handle different threshold key names
        if "dynamic_thresholds" in m:
            self.thresholds = m["dynamic_thresholds"]
            print("✅ Using 'dynamic_thresholds'")
        elif "thresholds" in m:
            self.thresholds = m["thresholds"]
            print("✅ Using 'thresholds'")
        elif "config" in m and "thresholds" in m["config"]:
            self.thresholds = m["config"]["thresholds"]
            print("✅ Using config thresholds")
        else:
            # Fallback to default thresholds
            print("⚠️  No thresholds found, using defaults")
            self.thresholds = {
                'calls_threshold': 50,
                'callees_threshold': 20, 
                'duration_threshold': 15,
                'high_diversity_ratio': 0.8
            }

        # Handle different weight key names
        if "rule_weights" in m:
            self.rule_weights = m["rule_weights"]
            print("✅ Using 'rule_weights'")
        elif "weights" in m:
            self.rule_weights = m["weights"]
            print("✅ Using 'weights'")
        elif "config" in m and "weights" in m["config"]:
            self.rule_weights = m["config"]["weights"]
            print("✅ Using config weights")
        else:
            # Fallback to default weights
            print("⚠️  No weights found, using defaults")
            self.rule_weights = {
                'high_callees': 0.25,
                'high_volume': 0.25, 
                'short_calls': 0.30,
                'high_diversity': 0.05
            }

        # Load caller history
        self.caller_history = m.get("caller_history", {})
        print(f"📊 Loaded caller history for {len(self.caller_history)} callers")
        
        # Performance optimizations
        self.enable_caching = enable_caching
        self.prediction_cache = {} if enable_caching else None
        self.cache_size = cache_size
        
        # In-memory caller history (real-time updates)
        self.history_maxlen = history_maxlen
        self.hist: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "recent": deque(maxlen=self.history_maxlen),
                "by_day": defaultdict(lambda: {"cnt": 0, "dur": 0.0, "uniq": set()}),
                "last_updated": datetime.now(),
            }
        )
        
        # Performance metrics
        self.metrics = {
            "total_predictions": 0,
            "cache_hits": 0,
            "avg_prediction_time": 0.0,
            "prediction_times": deque(maxlen=100),
            "start_time": datetime.now(),
        }

        # Load persistent history
        self.history_path = Path(history_path) if history_path else None
        if self.history_path and self.history_path.exists():
            self._load_history_json()

        # Warm start from SQLite
        if warm_start_days > 0:
            self._warm_start_from_sqlite(sqlite_db, warm_start_days)

        # Initialize from research caller history if available
        if self.caller_history:
            self._load_research_history()

        print("🚀 SpamInference initialized successfully!")
        print(f"   📈 Thresholds: {self.thresholds}")
        print(f"   ⚖️  Weights: {self.rule_weights}")

    def predict(self, call: Dict[str, Any]) -> Dict[str, Any]:
        """Optimized prediction with caching and performance tracking."""
        start_time = time.perf_counter()
        
        # Generate cache key if caching enabled
        cache_key = None
        if self.enable_caching:
            cache_key = self._generate_cache_key(call)
            if cache_key in self.prediction_cache:
                self.metrics["cache_hits"] += 1
                self.metrics["total_predictions"] += 1
                return self.prediction_cache[cache_key].copy()

        # Update history and extract features
        self._update_hist(call)
        feat = self._features(call)
        
        # Calculate scores
        rules = self._rule_flags(feat)
        mlprob = self._ml_prob(feat)

        # Weighted fusion with research history integration
        score = mlprob * 0.15 + sum(
            rules[r] * self.rule_weights.get(r, 0) for r in rules
        )

        # Enhanced prior from research history + real-time bias
        prior = self._get_enhanced_prior(call["caller_number"])
        score = 0.7 * score + 0.3 * prior
        score = max(0.0, min(score, 1.0))

        # Risk categorization
        risk = self._categorize_risk(score)

        result = {
            "caller_number": call["caller_number"],
            "timestamp": call["timestamp"],
            "spam_score": float(score),  # Ensure native Python float
            "prior_bias": float(prior),  # Ensure native Python float
            "risk_level": risk,
            "is_spam": bool(score >= 0.30),  # Ensure native Python bool
            "ml_score": float(mlprob),  # Ensure native Python float
            "triggered_rules": [r for r, v in rules.items() if v > 0],
            "confidence": float(self._calculate_confidence(feat, rules)),  # Ensure native Python float
        }

        # Convert any remaining numpy types
        result = convert_numpy_types(result)

        # Cache result if enabled
        if self.enable_caching and cache_key:
            self._update_cache(cache_key, result)

        # Update performance metrics
        prediction_time = time.perf_counter() - start_time
        self._update_metrics(prediction_time)

        return result

    def _generate_cache_key(self, call: Dict[str, Any]) -> str:
        """Generate deterministic cache key based on call features."""
        # Use caller + current day + recent call pattern
        caller = call["caller_number"]
        day = self._ts(call["timestamp"]).date().isoformat()
        
        # Get recent call pattern for cache key
        hist = self.hist[caller]
        recent_pattern = len(hist["recent"])
        daily_calls = hist["by_day"][day]["cnt"]
        
        key_data = f"{caller}_{day}_{recent_pattern}_{daily_calls}_{call['duration']}"
        return hashlib.md5(key_data.encode()).hexdigest()[:16]

    def _update_cache(self, key: str, result: Dict[str, Any]) -> None:
        """Update prediction cache with size limit."""
        if len(self.prediction_cache) >= self.cache_size:
            # Remove oldest entries (simple FIFO)
            oldest_keys = list(self.prediction_cache.keys())[:50]
            for k in oldest_keys:
                del self.prediction_cache[k]
        
        self.prediction_cache[key] = result.copy()

    def _get_enhanced_prior(self, caller_number: str) -> float:
        """Enhanced prior combining research history and real-time patterns."""
        prior = 0.0
        
        # Research history prior - handle different data structures
        if caller_number in self.caller_history:
            hist = self.caller_history[caller_number]
            
            # Handle different history formats
            scores = []
            if isinstance(hist, dict):
                if "spam_scores" in hist:
                    scores = hist["spam_scores"]
                elif "scores" in hist:
                    scores = hist["scores"]
            elif isinstance(hist, list):
                scores = hist
                
            if scores:
                # Weighted average: recent scores matter more
                weights = np.exp(np.linspace(-1, 0, len(scores)))  # Exponential decay
                prior = float(np.average(scores, weights=weights))  # Convert to native float
        
        # Real-time pattern adjustment
        if caller_number in self.hist:
            real_time_hist = self.hist[caller_number]
            # Adjust based on recent calling patterns
            recent_calls = len(real_time_hist["recent"])
            if recent_calls > 20:  # High activity
                prior = min(1.0, prior * 1.2)
        
        return prior

    def _categorize_risk(self, score: float) -> str:
        """Enhanced risk categorization with more nuanced levels."""
        if score < 0.15:
            return "VERY_LOW"
        elif score < 0.30:
            return "LOW"
        elif score < 0.45:
            return "MEDIUM"
        elif score < 0.65:
            return "HIGH"
        elif score < 0.80:
            return "VERY_HIGH"
        else:
            return "CRITICAL"

    def _calculate_confidence(self, feat: Dict[str, float], rules: Dict[str, float]) -> float:
        """Calculate prediction confidence based on data quality."""
        confidence = 0.8  # Base confidence
        
        # Adjust based on historical data availability
        caller = feat.get("total_calls_today", 0)
        if caller >= 10:
            confidence += 0.1
        elif caller >= 5:
            confidence += 0.05
        
        # Adjust based on rule agreement
        active_rules = sum(rules.values())
        if active_rules >= 2:
            confidence += 0.1
        
        return min(1.0, confidence)

    def _load_research_history(self) -> None:
        """Load historical data from research phase."""
        loaded = 0
        for caller, hist_data in self.caller_history.items():
            # Handle different history data structures
            scores = []
            if isinstance(hist_data, dict):
                if "spam_scores" in hist_data:
                    scores = hist_data["spam_scores"]
                elif "scores" in hist_data:
                    scores = hist_data["scores"]
            elif isinstance(hist_data, list):
                scores = hist_data
                
            if scores:
                # Initialize real-time history with research data
                self.hist[caller]["research_avg"] = float(np.mean(scores))  # Convert to native float
                self.hist[caller]["research_max"] = float(np.max(scores))  # Convert to native float
                loaded += 1
        
        print(f"✅ Loaded research history for {loaded} callers")

    def _update_metrics(self, prediction_time: float) -> None:
        """Update performance metrics."""
        self.metrics["total_predictions"] += 1
        self.metrics["prediction_times"].append(prediction_time)
        
        # Update running average
        times = list(self.metrics["prediction_times"])
        self.metrics["avg_prediction_time"] = float(np.mean(times))  # Convert to native float

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get comprehensive performance statistics."""
        uptime = (datetime.now() - self.metrics["start_time"]).total_seconds()
        
        stats = {
            "uptime_seconds": float(uptime),
            "total_predictions": int(self.metrics["total_predictions"]),
            "predictions_per_second": float(self.metrics["total_predictions"] / max(uptime, 1)),
            "cache_hit_rate": float(
                self.metrics["cache_hits"] / max(self.metrics["total_predictions"], 1)
                if self.enable_caching else 0.0
            ),
            "avg_prediction_time_ms": float(self.metrics["avg_prediction_time"] * 1000),
            "p95_prediction_time_ms": float(
                np.percentile(list(self.metrics["prediction_times"]), 95) * 1000
                if self.metrics["prediction_times"] else 0
            ),
            "memory_callers_tracked": int(len(self.hist)),
            "cache_size": int(len(self.prediction_cache) if self.enable_caching else 0),
        }
        
        # Convert any remaining numpy types
        return convert_numpy_types(stats)

    @staticmethod
    def _ts(ts: str) -> datetime:
        """Optimized timestamp parsing."""
        return datetime.fromisoformat(ts.rstrip("Z"))

    def _update_hist(self, call: Dict[str, Any], *, count_current: bool = True):
        """Enhanced history update with comprehensive deduplication."""
        c = call["caller_number"]
        t = self._ts(call["timestamp"])
        dd = t.date().isoformat()
        h = self.hist[c]
        h["last_updated"] = datetime.now()

        # Enhanced deduplication check - look at last 10 calls
        call_signature = {
            "callee": call["callee_number"],
            "dur": float(call["duration"]),
            "ts": t
        }
        
        # Check for duplicates in recent history (last 10 calls or 5 minutes)
        cutoff_time = t - timedelta(minutes=5)
        for recent_call in reversed(list(h["recent"])[-10:]):  # Check last 10 calls
            if recent_call["ts"] < cutoff_time:
                break  # Too old, stop checking
                
            # Check for near-duplicate
            if (
                recent_call["callee"] == call_signature["callee"] and
                abs(recent_call["dur"] - call_signature["dur"]) < 0.01 and
                abs((recent_call["ts"] - call_signature["ts"]).total_seconds()) < 30  # 30 second window
            ):
                print(f"🔄 Duplicate call detected for {c} -> {call['callee_number']} at {t}")
                return  # Skip this duplicate call

        # Generate call hash for more robust duplicate detection
        call_hash = hashlib.md5(
            f"{c}_{call['callee_number']}_{call['duration']}_{t.strftime('%Y%m%d%H%M%S')}"
            .encode()
        ).hexdigest()[:12]
        
        # Add call hash to detect exact duplicates
        if not hasattr(h, 'call_hashes'):
            h['call_hashes'] = set()
        
        if call_hash in h['call_hashes']:
            print(f"🔄 Exact duplicate hash detected for {c}: {call_hash}")
            return
        
        # Clean old hashes (keep only last 1000)
        if len(h['call_hashes']) > 1000:
            h['call_hashes'] = set(list(h['call_hashes'])[-500:])  # Keep newest 500
        
        h['call_hashes'].add(call_hash)

        # Add to history
        h["recent"].append(call_signature)
        
        if count_current:
            d = h["by_day"][dd]
            d["cnt"] += 1
            d["dur"] += float(call["duration"])
            d["uniq"].add(call["callee_number"])

    def _features(self, call: Dict[str, Any]) -> Dict[str, float]:
        """Optimized feature extraction."""
        c = call["caller_number"]
        t = self._ts(call["timestamp"])
        dd = t.date().isoformat()
        d = self.hist[c]["by_day"][dd]

        # Optimized burst calculation
        cutoff_time = t - timedelta(minutes=5)
        burst = sum(1 for x in self.hist[c]["recent"] if x["ts"] > cutoff_time)

        return {
            "duration": float(call["duration"]),
            "call_type_enc": float({"sms": 0, "voice": 1, "video": 2}.get(call.get("call_type", "voice"), 0)),
            "total_calls_today": float(d["cnt"]),
            "unique_callees_today": float(len(d["uniq"])),
            "avg_duration_today": float((d["dur"] / d["cnt"]) if d["cnt"] else 0.0),
            "contact_diversity_today": float((len(d["uniq"]) / d["cnt"]) if d["cnt"] else 0.0),
            "calls_in_burst_window": float(burst),
            "hour_of_day": float(t.hour),
            "day_of_week": float(t.weekday()),
        }

    def _rule_flags(self, f: Dict[str, float]) -> Dict[str, float]:
        """Rule-based scoring with flexible threshold keys."""
        # Handle different threshold key names
        callees_thresh = self.thresholds.get("callees_threshold", 
                                           self.thresholds.get("callees", 20))
        calls_thresh = self.thresholds.get("calls_threshold", 
                                         self.thresholds.get("calls", 50))
        duration_thresh = self.thresholds.get("duration_threshold", 
                                            self.thresholds.get("duration", 15))
        diversity_thresh = self.thresholds.get("high_diversity_ratio", 
                                             self.thresholds.get("diversity", 0.8))
        
        return {
            "high_callees": float(f["unique_callees_today"] >= callees_thresh),
            "high_volume": float(f["total_calls_today"] >= calls_thresh),
            "short_calls": float(
                f["avg_duration_today"] < duration_thresh
                and f["total_calls_today"] >= 2
            ),
            "high_diversity": float(f["contact_diversity_today"] >= diversity_thresh),
        }

    def _ml_prob(self, f: Dict[str, float]) -> float:
        """Optimized ML probability calculation."""
        X = pd.DataFrame([f]).astype(float)
        
        # Handle missing features gracefully
        if hasattr(self.scaler, 'feature_names_in_'):
            X = X.reindex(columns=self.scaler.feature_names_in_, fill_value=0)
        
        Xs = self.scaler.transform(X)

        iso_flag = float(self.isolation.decision_function(Xs)[0] < 0)

        rf_p = 0.0
        try:
            check_is_fitted(self.rf_model)
            rf_prob = self.rf_model.predict_proba(Xs)[0, 1]
            rf_p = float(rf_prob)  # Convert numpy float to native float
        except (NotFittedError, IndexError):
            pass
        
        return 0.7 * rf_p + 0.3 * iso_flag

    def _warm_start_from_sqlite(self, db_path: str, days: int) -> None:
        """Optimized warm start with proper datetime handling."""
        import sqlite3
        
        since = (datetime.now().date() - timedelta(days=days)).isoformat()
        
        try:
            with sqlite3.connect(db_path) as conn:
                # Modified query to combine date and timestamp columns
                df = pd.read_sql_query(
                    f"""SELECT caller_number, callee_number, duration, 
                              date || 'T' || timestamp AS full_timestamp,
                              date, timestamp
                       FROM call_logs 
                       WHERE date >= '{since}' 
                       ORDER BY date, timestamp""",
                    conn
                )

            processed_calls = 0
            skipped_calls = 0
            
            for _, row in df.iterrows():
                try:
                    # Combine date and timestamp into proper ISO format
                    full_timestamp = f"{row['date']}T{row['timestamp']}"
                    
                    # Validate the combined timestamp
                    datetime.fromisoformat(full_timestamp)
                    
                    self._update_hist({
                        "caller_number": str(row["caller_number"]),
                        "callee_number": str(row["callee_number"]),
                        "timestamp": full_timestamp,
                        "duration": float(row["duration"]),
                        "call_type": "voice",
                    }, count_current=False)
                    
                    processed_calls += 1
                    
                except (ValueError, TypeError) as e:
                    # Skip invalid timestamps but continue processing
                    skipped_calls += 1
                    if skipped_calls <= 5:  # Only show first 5 errors
                        print(f"⚠️  Skipped invalid timestamp: {row.get('date', 'N/A')} {row.get('timestamp', 'N/A')} - {e}")
                    continue
                    
            print(f"✅ Warm-started with {processed_calls} calls from last {days} days")
            if skipped_calls > 0:
                print(f"⚠️  Skipped {skipped_calls} calls with invalid timestamps")
                
        except sqlite3.Error as e:
            print(f"❌ Database error during warm start: {e}")
        except Exception as e:
            print(f"⚠️  Warm start failed: {e}")

    def save_history_json(self) -> None:
        """Enhanced history saving with compression."""
        if not self.history_path:
            print("⚠️  No history_path set")
            return
            
        try:
            # Only save recent, active callers
            active_cutoff = datetime.now() - timedelta(days=7)
            serializable = {}
            
            for c, v in self.hist.items():
                if v.get("last_updated", datetime.min) > active_cutoff:
                    recent_calls = []
                    for call in v["recent"]:
                        call_data = dict(call)
                        if isinstance(call_data["ts"], datetime):
                            call_data["ts"] = call_data["ts"].isoformat()
                        recent_calls.append(call_data)
                    
                    by_day_data = {}
                    for d, x in v["by_day"].items():
                        by_day_data[d] = {
                            "cnt": x["cnt"], 
                            "dur": x["dur"], 
                            "uniq": list(x["uniq"])
                        }
                    
                    serializable[c] = {
                        "recent": recent_calls,
                        "by_day": by_day_data,
                        "last_updated": v["last_updated"].isoformat()
                    }
            
            # Convert any numpy types before JSON serialization
            serializable = convert_numpy_types(serializable)
            
            with open(self.history_path, 'w') as f:
                json.dump(serializable, f, separators=(',', ':'))  # Compact JSON
                
            print(f"💾 Saved {len(serializable)} active callers to {self.history_path}")
            
        except Exception as e:
            print(f"❌ Save failed: {e}")

    def _load_history_json(self) -> None:
        """Load history with validation."""
        try:
            if not self.history_path.exists():
                return
                
            with open(self.history_path, 'r') as f:
                data = json.load(f)
                
            loaded = 0
            for c, v in data.items():
                if isinstance(v, dict) and "recent" in v:
                    recent_data = []
                    for call in v["recent"]:
                        if "ts" in call:
                            try:
                                call["ts"] = datetime.fromisoformat(call["ts"].rstrip("Z"))
                                recent_data.append(call)
                            except ValueError:
                                continue
                    
                    recent = deque(recent_data, maxlen=self.history_maxlen)
                    by_day = defaultdict(lambda: {"cnt": 0, "dur": 0.0, "uniq": set()})
                    
                    for d, x in v.get("by_day", {}).items():
                        if isinstance(x, dict):
                            by_day[d] = {
                                "cnt": x.get("cnt", 0), 
                                "dur": x.get("dur", 0.0), 
                                "uniq": set(x.get("uniq", []))
                            }
                    
                    self.hist[c] = {
                        "recent": recent, 
                        "by_day": by_day,
                        "last_updated": datetime.fromisoformat(
                            v.get("last_updated", datetime.now().isoformat())
                        )
                    }
                    loaded += 1
                    
            print(f"✅ Loaded {loaded} callers from history")
            
        except Exception as e:
            print(f"⚠️  History load error: {e}")

    def get_caller_summary(self, caller_number: str) -> Dict[str, Any]:
        """Get comprehensive summary for a specific caller."""
        if caller_number not in self.hist:
            return {"error": "Caller not found"}
        
        h = self.hist[caller_number]
        recent_calls = list(h["recent"])
        
        # Calculate summary stats
        total_calls = sum(d["cnt"] for d in h["by_day"].values())
        total_duration = sum(d["dur"] for d in h["by_day"].values())
        unique_callees = len(set().union(*(d["uniq"] for d in h["by_day"].values())))
        
        # Recent activity (last 24 hours)
        yesterday = (datetime.now() - timedelta(days=1)).date().isoformat()
        today = datetime.now().date().isoformat()
        
        recent_activity = {
            "today": h["by_day"][today],
            "yesterday": h["by_day"].get(yesterday, {"cnt": 0, "dur": 0.0, "uniq": set()})
        }
        
        summary = {
            "caller_number": caller_number,
            "total_calls": int(total_calls),
            "total_duration": float(total_duration),
            "unique_callees": int(unique_callees),
            "avg_call_duration": float(total_duration / max(total_calls, 1)),
            "contact_diversity": float(unique_callees / max(total_calls, 1)),
            "recent_calls_count": len(recent_calls),
            "last_updated": h["last_updated"].isoformat(),
            "recent_activity": {
                "today_calls": int(recent_activity["today"]["cnt"]),
                "yesterday_calls": int(recent_activity["yesterday"]["cnt"]),
                "today_unique_callees": len(recent_activity["today"]["uniq"]),
            },
            "research_history": {
                "avg_score": float(h.get("research_avg", 0.0)),
                "max_score": float(h.get("research_max", 0.0))
            }
        }
        
        return convert_numpy_types(summary)

    def bulk_predict(self, calls: list) -> list:
        """Process multiple calls efficiently."""
        results = []
        for call in calls:
            try:
                result = self.predict(call)
                results.append(result)
            except Exception as e:
                results.append({
                    "caller_number": call.get("caller_number", "unknown"),
                    "error": str(e),
                    "timestamp": call.get("timestamp", "unknown")
                })
        
        return results
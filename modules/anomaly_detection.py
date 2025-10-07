# modules/anomaly_detection.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from scipy.stats import zscore

def detect_anomaly(reference_data, new_data_row, behavioral_features=None):
    if behavioral_features is None:
        behavioral_features = ['#followers', '#follows', '#posts', 'profile pic', 'private']
    
    # Combine and filter only on selected features
    df = pd.concat([reference_data, new_data_row], ignore_index=True)
    df = df[behavioral_features]

    # Z-Score Anomaly
    z_scores = df.apply(zscore, axis=0)
    df['z_score'] = z_scores.abs().max(axis=1)
    z_score_flag = df['z_score'].iloc[-1] > 3

    # DBSCAN Anomaly
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df.drop(columns=['z_score']))
    dbscan = DBSCAN(eps=1.5, min_samples=3)
    labels = dbscan.fit_predict(X_scaled)
    dbscan_flag = labels[-1] == -1

    is_fake = z_score_flag or dbscan_flag
    return is_fake, z_score_flag, dbscan_flag

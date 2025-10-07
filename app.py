import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from scipy.stats import zscore
from modules.anomaly_detection import detect_anomaly
from modules.data_scraper import fetch_instagram_profile_data
from modules.gpt_bio_analysis import analyze_bio_text
from modules.cnn_profile_pic_analysis import is_profile_pic_suspicious

st.set_page_config(page_title="Hybrid Fake Account Detector", layout="wide")
st.title("🕵️ Hybrid Fake Account Detector")

# Sidebar Navigation
st.markdown("## Select a Mode of Analysis")
selected_tab = st.radio("Choose how you'd like to detect fake accounts:", 
                        ["📊 Analyze Dataset", "🧑‍💻 Manual Entry", "🌐 Real-Time Instagram"], horizontal=True)

# Global variable for dataframe
if 'df' not in st.session_state:
    st.session_state.df = None

# Analyze Dataset (Upload + Visuals + Download)
if selected_tab == "📊 Analyze Dataset":
    st.subheader("📁 Upload Dataset")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.success("Dataset successfully loaded!")

        st.write("### Raw Data")
        st.dataframe(df.head())

        behavioral_features = ['profile pic', 'private', '#posts', '#followers', '#follows']
        if not all(col in df.columns for col in behavioral_features):
            st.error("Required columns not found in the uploaded dataset.")
        else:
            df = df.dropna(subset=behavioral_features)
            df['profile pic'] = df['profile pic'].astype(int)
            df['private'] = df['private'].astype(int)

            # Z-Score Detection
            z_score_threshold = 3
            z_scores = np.abs(zscore(df[behavioral_features]))
            df['z_score'] = np.max(z_scores, axis=1)
            df['z_score_anomaly'] = df['z_score'] > z_score_threshold

            # DBSCAN Clustering
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(df[behavioral_features])
            dbscan = DBSCAN(eps=1.5, min_samples=5)
            df['dbscan_label'] = dbscan.fit_predict(X_scaled)
            df['dbscan_anomaly'] = df['dbscan_label'] == -1

            df['final_fake_flag'] = df[['z_score_anomaly', 'dbscan_anomaly']].sum(axis=1) > 0

            st.session_state.df = df
            st.success("✅ Anomaly detection completed!")

            st.write("### Anomaly Detection Results")
            st.dataframe(df[['z_score', 'z_score_anomaly', 'dbscan_label', 'dbscan_anomaly', 'final_fake_flag']].head())

            st.write("### 📊 Visual Insights")

            # Pie chart of anomaly vs normal
            anomaly_counts = df['final_fake_flag'].value_counts()
            fig1, ax1 = plt.subplots()
            ax1.pie(anomaly_counts, labels=['Genuine', 'Fake'], autopct='%1.1f%%', startangle=90, colors=["#66b3ff", "#ff6666"])
            ax1.axis('equal')
            st.pyplot(fig1)

            # Boxplot for distribution
            st.write("#### Feature Distribution Boxplot")
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            sns.boxplot(data=df[behavioral_features], ax=ax2)
            st.pyplot(fig2)

            # DBSCAN clusters
            st.write("#### DBSCAN Clusters")
            fig3, ax3 = plt.subplots()
            scatter = ax3.scatter(df['#followers'], df['#follows'], c=df['dbscan_label'], cmap='viridis', alpha=0.7)
            ax3.set_xlabel("#followers")
            ax3.set_ylabel("#follows")
            ax3.set_title("DBSCAN Clustering")
            st.pyplot(fig3)

            # Download Results
            st.subheader("📅 Download Detected Results")
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📅 Download Flagged Results",
                data=csv,
                file_name='detected_fake_accounts.csv',
                mime='text/csv'
            )

elif selected_tab == "🧑‍💻 Manual Entry":
    st.subheader("Enter Account Features")

    pic = st.selectbox("Has Profile Picture?", [1, 0], format_func=lambda x: "Yes" if x else "No")
    private = st.selectbox("Private Account?", [1, 0], format_func=lambda x: "Yes" if x else "No")
    posts = st.number_input("# Posts", min_value=0)
    followers = st.number_input("# Followers", min_value=0)
    follows = st.number_input("# Follows", min_value=0)

    if st.button("Analyze Manual Entry"):
        reference_data = pd.read_csv("dataset.csv")[['profile pic', 'private', '#posts', '#followers', '#follows']].dropna()

        row = pd.DataFrame([{
            'profile pic': pic,
            'private': private,
            '#posts': posts,
            '#followers': followers,
            '#follows': follows
        }])

        fake, zf, dbf = detect_anomaly(reference_data, row)

        st.markdown("### 🧠 Manual Entry Analysis Result")

        # Visual card
        col1, col2 = st.columns([1, 2])
        with col1:
            if fake:
                st.error("🚩 **Likely FAKE Account**")
            else:
                st.success("✅ **Likely GENUINE Account**")
        with col2:
            reason = []
            if zf: reason.append("Unusual behavior (Z-Score)")
            if dbf: reason.append("Outlier in clustering (DBSCAN)")
            if not (zf or dbf): reason.append("Behavior within normal range")
            st.markdown("**Reason:** " + ", ".join(reason))

        # Result breakdown
        st.markdown("#### 📌 Anomaly Detection Summary")
        st.markdown(f"- Z-Score Flag: **{'🚨 Anomaly' if zf else '✅ Normal'}**")
        st.markdown(f"- DBSCAN Flag: **{'🚨 Outlier' if dbf else '✅ Clustered'}**")

        # Radar Chart
        st.markdown("#### 📊 Behavior Profile (Radar Chart)")
        labels = ['Profile Pic', 'Private', 'Posts', 'Followers', 'Follows']
        values = [pic, private, posts, followers, follows]
        max_values = [1, 1, reference_data['#posts'].max(), reference_data['#followers'].max(), reference_data['#follows'].max()]
        normalized = [v / m if m != 0 else 0 for v, m in zip(values, max_values)]

        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        normalized += normalized[:1]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax.fill(angles, normalized, color='skyblue', alpha=0.4)
        ax.plot(angles, normalized, color='blue', linewidth=2)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels([])
        ax.set_title("Account Behavior Radar Chart", size=15)
        st.pyplot(fig)

# Real-Time Instagram
elif selected_tab == "🌐 Real-Time Instagram":
    st.subheader("Analyze Public Instagram Profile")
    username = st.text_input("Enter username (must be public)")

    if st.button("Analyze Instagram Profile"):
        try:
            reference_data = pd.read_csv("dataset.csv")[['profile pic', 'private', '#posts', '#followers', '#follows']].dropna()
            data = fetch_instagram_profile_data(username)

            st.image(data['profile_pic_url'], caption="Profile Picture", width=150)

            row = pd.DataFrame([{
                'profile pic': data['profile pic'],
                'private': data['private'],
                '#posts': data['#posts'],
                '#followers': data['#followers'],
                '#follows': data['#follows']
            }])

            fake, zf, dbf = detect_anomaly(reference_data, row)
            bio_flag = analyze_bio_text(data['bio'])
            img_flag = is_profile_pic_suspicious(data['profile_pic_url'])

            total_flags = sum([fake, bio_flag, img_flag])

            # Visual feedback
            col1, col2 = st.columns([1, 2])
            with col1:
                if total_flags >= 2:
                    st.error("🚩 **Likely FAKE Account**")
                else:
                    st.success("✅ **Likely GENUINE Account**")
            with col2:
                reason = []
                if fake:
                    if zf: reason.append("Z-Score anomaly")
                    if dbf: reason.append("DBSCAN outlier")
                if bio_flag: reason.append("Suspicious bio")
                if img_flag: reason.append("Unusual profile pic")
                if not reason:
                    reason.append("All indicators are normal")
                st.markdown("**Reason:** " + ", ".join(reason))

            # Breakdown
            st.markdown("#### 🧠 Detailed Analysis")
            st.markdown(f"- **Z-Score / DBSCAN**: {'🚨 Fake' if fake else '✅ Normal'}")
            st.markdown(f"- **Bio Text Analysis**: {'🚩 Suspicious' if bio_flag else '✅ Clean'}")
            st.markdown(f"- **Profile Pic Analysis**: {'🚩 Suspicious' if img_flag else '✅ Looks OK'}")

            # Radar chart for behavior profile
            st.markdown("#### 📊 Account Behavior Radar Chart")
            labels = ['Profile Pic', 'Private', 'Posts', 'Followers', 'Follows']
            values = [data['profile pic'], data['private'], data['#posts'], data['#followers'], data['#follows']]
            max_values = [1, 1, reference_data['#posts'].max(), reference_data['#followers'].max(), reference_data['#follows'].max()]
            normalized = [v / m if m != 0 else 0 for v, m in zip(values, max_values)]
            angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
            normalized += normalized[:1]
            angles += angles[:1]

            fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
            ax.fill(angles, normalized, color='skyblue', alpha=0.4)
            ax.plot(angles, normalized, color='blue', linewidth=2)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(labels)
            ax.set_yticklabels([])
            ax.set_title(f"Behavior Profile: @{username}", size=15)
            st.pyplot(fig)

        except Exception as e:
            st.error(f"❌ Failed to fetch data: {e}")

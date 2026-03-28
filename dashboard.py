import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Neuro AirDraw Dashboard", layout="wide")

st.title("🧠 Neuro AirDraw Dashboard")

# Load data safely
try:
    df = pd.read_csv("session_data.csv")
except:
    st.error("No data found. Run neuro.py first.")
    st.stop()

# Convert time to readable format
df["time"] = df["time"] - df["time"].iloc[0]

# ------------------ METRICS ------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Blinks", int(df["blink_count"].max()))

with col2:
    focus_percent = df["focus"].mean() * 100
    st.metric("Focus %", f"{focus_percent:.2f}%")

with col3:
    st.metric("Session Duration (sec)", int(df["time"].iloc[-1]))

st.divider()

# ------------------ GRAPH 1 ------------------
st.subheader("📊 Focus Over Time")

fig1, ax1 = plt.subplots()
ax1.plot(df["time"], df["focus"])
ax1.set_xlabel("Time (seconds)")
ax1.set_ylabel("Focus (1=Focused, 0=Distracted)")
st.pyplot(fig1)

# ------------------ GRAPH 2 ------------------
st.subheader("👁️ Blink Activity")

fig2, ax2 = plt.subplots()
ax2.plot(df["time"], df["blink_count"])
ax2.set_xlabel("Time (seconds)")
ax2.set_ylabel("Blink Count")
st.pyplot(fig2)

# ------------------ RAW DATA ------------------
st.subheader("📄 Raw Data")
st.dataframe(df.tail(20))
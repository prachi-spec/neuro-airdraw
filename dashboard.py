import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("🧠 Neuro AirDraw Dashboard")

df = pd.read_csv("session_data.csv")

st.subheader("Focus Over Time")
plt.plot(df["focus"])
plt.ylabel("Focus (1=Focused, 0=Distracted)")
plt.xlabel("Time")
st.pyplot(plt)

st.subheader("Blink Count")
st.line_chart(df["blink_count"])

st.subheader("Summary")
st.write(f"Total Blinks: {df['blink_count'].max()}")
st.write(f"Focus Percentage: {df['focus'].mean()*100:.2f}%")
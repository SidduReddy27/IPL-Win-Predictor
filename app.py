import streamlit as st
import pickle
import numpy as np
from groq import Groq

client = Groq(api_key="YOUR_GROQ_KEY_HERE")


with open('ipl_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

teams = sorted([
    'Kolkata Knight Riders', 'Royal Challengers Bangalore',
    'Chennai Super Kings', 'Kings XI Punjab',
    'Rajasthan Royals', 'Delhi Daredevils',
    'Mumbai Indians', 'Sunrisers Hyderabad',
    'Delhi Capitals', 'Punjab Kings'
])

st.title("🏏 IPL Win Predictor")
st.subheader("Predict match outcome using AI + Machine Learning")

batting_team = st.selectbox("Batting Team", teams)
bowling_team = st.selectbox("Bowling Team", teams)
inning = st.selectbox("Inning", [1, 2])
total_runs = st.slider("Runs Scored", 0, 300, 150)
total_wickets = st.slider("Wickets Fallen", 0, 10, 3)
total_overs = st.slider("Overs Played", 1, 20, 15)

if st.button("Predict Winner 🏏"):
    if batting_team == bowling_team:
        st.error("Batting and Bowling teams cannot be the same!")
    else:
        try:
            batting_encoded = le.transform([batting_team])[0]
            bowling_encoded = le.transform([bowling_team])[0]
        except:
            st.error("Team not found in training data!")
            st.stop()

        input_data = np.array([[total_runs, total_wickets,
                                total_overs, inning,
                                batting_encoded, bowling_encoded]])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        win_prob = round(probability[1] * 100, 2)
        lose_prob = round(probability[0] * 100, 2)

        if prediction == 1:
            st.success(f"🏆 {batting_team} is likely to WIN!")
        else:
            st.error(f"❌ {batting_team} is likely to LOSE!")

        col1, col2 = st.columns(2)
        col1.metric("Win Probability", f"{win_prob}%")
        col2.metric("Loss Probability", f"{lose_prob}%")

        with st.spinner("Getting AI Commentary..."):
            prompt = f"""You are an expert IPL cricket commentator.
            {batting_team} is batting against {bowling_team} in inning {inning}.
            They have scored {total_runs} runs, lost {total_wickets} wickets in {total_overs} overs.
            The ML model predicts {batting_team} has {win_prob}% chance of winning.
            Give an exciting 3-4 line cricket commentary explaining this situation!"""

            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}]
                )
            st.subheader("🎙️ AI Commentary")
            st.write(response.choices[0].message.content)
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np
from groq import Groq


with open('ipl_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)


client = Groq(api_key="YOUR_GROQ_KEY_HERE")

app = FastAPI()

class MatchData(BaseModel):
    batting_team: str
    bowling_team: str
    inning: int
    total_runs: int
    total_wickets: int
    total_overs: int

# Root endpoint
@app.get("/")
def home():
    return {"message": "IPL Win Predictor API is running!"}

# Prediction endpoint
@app.post("/predict")
async def predict(data: MatchData):
  
    batting_encoded = le.transform([data.batting_team])[0]
    bowling_encoded = le.transform([data.bowling_team])[0]

    input_data = np.array([[data.total_runs, data.total_wickets,
                            data.total_overs, data.inning,
                            batting_encoded, bowling_encoded]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    win_prob = round(probability[1] * 100, 2)

    prompt = f"""You are an expert IPL cricket commentator.
    {data.batting_team} is batting against {data.bowling_team} in inning {data.inning}.
    They have scored {data.total_runs} runs, lost {data.total_wickets} wickets in {data.total_overs} overs.
    The ML model predicts {data.batting_team} has {win_prob}% chance of winning.
    Give an exciting 3-4 line cricket commentary!"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    commentary = response.choices[0].message.content

    return {
        "batting_team": data.batting_team,
        "bowling_team": data.bowling_team,
        "win_probability": f"{win_prob}%",
        "result": "WIN" if prediction == 1 else "LOSE",
        "commentary": commentary
    }
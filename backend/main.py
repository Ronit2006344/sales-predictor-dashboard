from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="Sales Prediction API")

# Enable CORS so our frontend can communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model at startup
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Define the expected JSON request body
class SalesInput(BaseModel):
    tv: float
    radio: float
    newspaper: float

@app.get("/")
def home():
    return {"message": "Sales Prediction API is running!"}

@app.post("/predict")
def predict_sales(data: SalesInput):
    # Convert input data to 2D array for the scikit-learn model
    input_data = np.array([[data.tv, data.radio, data.newspaper]])
    
    # Make prediction
    prediction = model.predict(input_data)
    
    # Return response (extract float from numpy array output)
    return {"predicted_sales": round(float(prediction[0]), 2)}
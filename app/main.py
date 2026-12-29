import joblib                                        #Loads the model file you saved
import pandas as pd                               #Builds the one-row table the model expects
from fastapi import FastAPI                         #The web framework
from pydantic import BaseModel, Field               #Describes and checks the incoming data

app = FastAPI(title="House Price API")                 #creates the application. The title appears on the docs page.
model = joblib.load("models/model.joblib")         #loads the trained model once, at startup. Loading it on every request would be slow.




#Input validation
class House(BaseModel):                                                #describes what a valid request looks like.
    median_income: float = Field(gt=0, le=20, examples=[5.0])          #means the value must be a number. It is in units of $10,000, so 5.0 means $50,000.
    house_age: float = Field(ge=0, le=100, examples=[20])             #sets the allowed range: gt is greater than, ge is greater than or equal to, and le is less than or equal to.
    average_rooms: float = Field(gt=0, le=50, examples=[6])
    average_occupancy: float = Field(gt=0, le=20, examples=[3])
    latitude: float = Field(ge=32, le=42, examples=[34.05])                #The latitude and longitude limits roughly cover California, the only place the model knows about.
    longitude: float = Field(ge=-125, le=-114, examples=[-118.25])


#Health check
@app.get("/health")
def health():
    return {"status": "ok"}



#Prediction
@app.post("/predict")                                         #uses POST because the caller sends data.
def predict(house: House):                 #makes FastAPI check the request against House first. Bad data gets a 422 error and never reaches the model.
    row = pd.DataFrame([{                     #builds a table with one row. The column names and order must match FEATURES in train.py
        "MedInc": house.median_income,
        "HouseAge": house.house_age,
        "AveRooms": house.average_rooms,
        "AveOccup": house.average_occupancy,
        "Latitude": house.latitude,
        "Longitude": house.longitude,
    }])
    prediction = model.predict(row)[0]                                       #returns a list of predictions, and [0] takes the first and only one.
    return {"predicted_price_usd": round(float(prediction) * 100_000)}            #converts the result to whole dollars.
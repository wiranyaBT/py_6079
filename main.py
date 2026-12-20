# def main():
#     print("Hello from py-b!")


# if __name__ == "__main__":
#     main()


# from fastapi import FastAPI
# app = FastAPI()
# @app.get("/")
# def home():
#     return {"message": "Hello from py-b!"}


# @app.get("/hello/{name}")
# def hello(name: str):
#     return {"message": f"Hello {name} from py-b!"}

from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

ml = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model at startup
    ml["model"] = joblib.load("model_6079.joblib")
    yield
    # Cleanup code can go here if needed
    ml.clear()



app = FastAPI(title="Fliht Price API-wiranya", lifespan=lifespan)

class FlightInput(BaseModel):
    duration: float = Field(..., description="ชั่วโมงบิน (1-24)")
    stops: int = Field(..., description="จำนวนจุดแวะพัก (0-2)")
    days_left: int = Field(..., description="จำนวนวันเหลือก่อนเดินทาง (1-120)")

class FlightOutput(BaseModel):
    price: float = Field(..., description="ราคาตั๋วเครื่องบินที่คาดการณ์ (บาท)")
    currency: str = Field(..., description="สกุลเงินของราคาตั๋วเครื่องบิน")

@app.get("/")
def home():
    return {"message": "Flight Price API is running!"}

#@app.get("/")
#def hello(name: str):
#    return {"message": f"Hello {name} from Flight Price API!"}


@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None, limit: int = 10):
    return {"item_id": item_id, "q": q , "limit": limit, "type": {
        item_id: type(item_id).__name__,
        "limit": type(limit).__name__,
    }}


@app.post("/predict", response_model=FlightOutput)
def predict_flight_price(input_data: FlightInput):
    # Prepare the input data for prediction
    features = [[input_data.duration, input_data.stops, input_data.days_left]]
    
    # Make the prediction using the loaded model
    predicted_price = ml["model"].predict(features)[0]
    
    # Return the predicted price and currency
    return FlightOutput(price=round(predicted_price, 2), currency="THB")


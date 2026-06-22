# # FASTAPI : FastAPI is a modern, fast (high-performance), web framework for building APIs with Python 3.6+ based on standard Python type hints. It is designed to be easy to use and to provide high performance, making it a popular choice for building APIs in Python.

# # CRUD operations : C : CREATE(POST) , R : READ(GET) , U : UPDATE(PUT) , D : DELETE(DELETE)

# # Import the necessary libraries


# from fastapi import FastAPI
# from classFile import PredictionInput

# from fastapi.middleware.cors import CORSMiddleware
# from settings import model

# from models import df




# app = FastAPI()

# origins = [
#     "http://127.0.0.1:5500",
#     "http://localhost:5500",
# ]

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=origins,
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


# @app.get('/')
# def get_Details():
#     return {
#         "location": sorted(df['location'].unique().tolist()),
#         # "society": sorted(df['society'].unique()).tolist()
#     }


# @app.get("/societies")
# def get_Societies(location: str):
#     societies = df[df['location'] == location]['society'].unique().tolist()
#     return {"societies": societies}

# # @app.get('/')
# # def get_Details():
# #     return db

# # newdb = {
# #     "Name": "Jane Doe",
# #     "Address": "456 Oak Ave",
# #     "Phone": "555-5678",
# #     "Email": "janedoe@example.com"
# # }

# # @app.get('/details')
# # def create_Details():
# #     return newdb


# @app.post('/input')
# #  def create_input(input: PredictionInput):
# def create_input(predict: PredictionInput):
#     # return {"message": "Data Stored Into a Class", "input": predict}
#     return {"message": "Data Stored Into a Class",
#             "value 1": predict.location_Enc,
#             "value 2": predict.society_Enc,
#             "value 3": predict.total_sqft,
#             "value 4": predict.bath,
#             "value 5": predict.balcony}






# import all required library 
from fastapi import FastAPI
from classFile import PreditionInput
from fastapi.middleware.cors import CORSMiddleware
from models import df
import pandas 
import pickle
app  = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins = ["http://127.0.0.1:5500"],
    allow_credentials = True,
    allow_methods= ["*"], 
    allow_headers= ["*"] 
)

@app.get("/")
def get_Details():
    return {
        "location":sorted(df['location'].unique().tolist())
    }


@app.get("/societies/{location}")
def get_societies(location:str):
    societies = (
        df[df["location"] == location]["society"]
        .dropna()
        .unique()
        .tolist()
    )
    return {
        "societies" : societies
    }






model = pickle.load(open(r"model.pkl","rb"))

scaler = pickle.load(open(r"scaler.pkl","rb"))

society_map = pickle.load(open(r"society_map.pkl","rb"))

feature_columns =  pickle.load(open(r"features.pkl","rb"))

location = pickle.load(open("location_map.pkl","rb"))


@app.post("/input")
def create_input(predict:PreditionInput):
    return {"message":"data stored into a class ",
            "value 1 ": predict.total_sqft,
            "value 2 ":predict.bath,
            "balcony":predict.balcony,
            "location_Enc":predict.location_Enc,
            "society_Enc":predict.society_Enc
            }

@app.post("/predict")
def predict_price(data:PreditionInput):
    location_encoded = location.get(data.location_Enc, 0)
    society_encoded = society_map.get(data.society_Enc, 0)

    input_data = pandas.DataFrame([{
        "total_sqft": data.total_sqft,
        "bath": data.bath,
        "balcony": data.balcony,
        "location_Enc": location_encoded,
        "society_Enc": society_encoded
    }],
         columns=feature_columns
    )

    scaler_data = scaler.transform(input_data)
    prediction = model.predict(scaler_data)[0]

    return {
        "predicted_price_lakhs": round(float(prediction), 2)
    }
































# from fastapi import FastAPI
# from fastapi.middleware.cors import CORSMiddleware

# from classFile import PredictionInput
# from settings import (
#     model,
#     scaler,
#     location_map,
#     society_map,
#     features
# )

# from models import df

# import pandas as pd

# app = FastAPI()

# origins = [
#     "http://127.0.0.1:5500",
#     "http://localhost:5500",
# ]

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=origins,
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# @app.get("/")
# def get_locations():
#     return {
#         "location": sorted(df["location"].unique().tolist())
#     }


# @app.get("/societies")
# def get_societies(location: str):

#     societies = (
#         df[df["location"] == location]["society"]
#         .dropna()
#         .unique()
#         .tolist()
#     )

#     return {
#         "societies": sorted(societies)
#     }


# @app.post("/predict")
# def predict_house(data: PredictionInput):

#     location_enc = location_map.get(data.location, 0)

#     society_enc = society_map.get(data.society, 0)

#     X = pd.DataFrame([{
#         "location_Enc": location_enc,
#         "society_Enc": society_enc,
#         "total_sqft": data.total_sqft,
#         "bath": data.bath,
#         "balcony": data.balcony
#     }])

#     X = X[features]

#     X_scaled = scaler.transform(X)

#     prediction = model.predict(X_scaled)[0]

#     return {
#         "predicted_price_lakhs": round(float(prediction), 2)
#     }




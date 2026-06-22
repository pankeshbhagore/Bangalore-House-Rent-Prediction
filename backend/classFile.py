# from pydantic import BaseModel

# class PredictionInput(BaseModel):
#     location: str
#     society: str
#     total_sqft: float
#     bath: int
#     balcony: int




from pydantic import BaseModel

class PreditionInput(BaseModel):
    total_sqft : float
    bath : float
    balcony :float
    location_Enc : str
    society_Enc : str
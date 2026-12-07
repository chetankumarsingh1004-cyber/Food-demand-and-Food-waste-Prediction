import os 
import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

model_file= "MODEL.PKL"
Pipeline_file = "PIPELINE.PKL"

def create_preprocessor():
    num_pipeline = Pipeline([

    ])
    cat_piepline = Pipeline([

    ])
    preprocessor = ColumnTransformer(

    )

    return preprocessor

if not os.path.exists(model_file):
    data = pd.read_csv("demand_prediction.csv")


 



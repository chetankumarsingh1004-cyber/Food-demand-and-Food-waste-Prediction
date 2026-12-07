import os
import pandas as pd
import numpy as np
import joblib


from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"


def create_preprocessor(num_attribs, cat_attribs):
    
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy="most_frequent")),
        ('encoded', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('numerical',num_pipeline,num_attribs),
        ('categorical',cat_pipeline,cat_attribs)
    ])

    return preprocessor



if not os.path.exists(MODEL_FILE):
    df = pd.read_csv("demand_prediction.csv")
    data = df.drop("date", axis= 1)
#print(data)

    #separete the label and feature
    X= data.drop("actual_consumption", axis = 1)   #feature
    y = data['actual_consumption']
        #use train test split
    from sklearn.model_selection import train_test_split
    X_train,X_test,y_train,y_test = train_test_split(
        X,y,
        test_size= 0.2,
        random_state= 42

    )
    num_attribs =['day_of_week','expected_people','previous_day_consumption','avg_consumption_last_7_days','previous_week_same_day_consumption','temperature_c','holiday','special_event','day_of_month','month','week_of_year']
    cat_attribs=['menu','meal_type']

    # CHECK COLUMNS
    print("X_train columns:")
    print(X_train.columns.tolist())

    missing_columns = [
        col for col in num_attribs + cat_attribs
        if col not in X_train.columns
    ]

    print("Missing columns:", missing_columns)

    preprocessor = create_preprocessor(num_attribs, cat_attribs)
    X_train_processed= preprocessor.fit_transform(X_train)

    

    model = LinearRegression()
    model.fit(X_train_processed, y_train)

    #save the model
    joblib.dump(model, MODEL_FILE)
    joblib.dump(preprocessor, PIPELINE_FILE)

    print("model trained and saved")


else:
    #do inference
    model = joblib.load(MODEL_FILE)
    Pipeline = joblib.load(PIPELINE_FILE)

    input_data =pd.read_csv("input.csv")
    transformed_input = Pipeline.transform(input_data)
    prediction= model.predict(transformed_input)
    input_data["actual_consumption"] = prediction


    input_data.to_csv("output.csv", index= False)
    print("inference complete. result saved to output.csv")

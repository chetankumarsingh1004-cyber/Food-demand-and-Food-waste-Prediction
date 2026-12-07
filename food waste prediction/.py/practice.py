import pandas as pd
import numpy as np

#read the file
df = pd.read_csv('food_waste_prediction.csv')
# print(data)

#lets do some feature eng
df["date"] = pd.to_datetime(df["date"])

df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

# print(df)

#delete the date columns
data = df.drop('date', axis=1)
#print(data)

#separate labels and feature
X = data.drop('predicted_demand', axis= 1)
y = data['predicted_demand']

# print(X)
# print(y)

#split the data
from sklearn.model_selection import train_test_split

X_train,X_test, y_train, y_test = train_test_split(
    X,y,
    test_size= 0.2,
    random_state=42
)

num_attribs = ['day_of_week','expected_people','food_prepared','previous_day_consumption','avg_consumption_last_7_days','temperature_c','holiday','special_event','predicted_demand','day_of_month','month','week_of_year']
cat_attribs = ['meal_type','menu']

#now make pipline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def create_preprocessor():

    num_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy= 'median')),
        ("scaler", StandardScaler())
    ])


    cat_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy='most_frequent')),
        ("encode", OneHotEncoder(handle_unknown= 'ignore'))
        
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_attribs),
        ('cat', cat_pipeline, cat_attribs)
    ])

    return preprocessor

from sklearn.linear_model import LinearRegression
model = Pipeline([
    ("classifier", create_preprocessor()),
    ("model", LinearRegression())
])

model.fit(X_train , y_train)


prediction = model.predict(X_train)
print(prediction)


import pandas as pd 
import numpy as np

df = pd.read_csv("food_waste_prediction.csv")
#print(df)

#do some feature eng 
df["date"] = pd.to_datetime(df["date"])

df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)


#print(df)

data = df.drop('date', axis=1)
#print(data)

#lets separate the feature and labels
X = data.drop('actual_food_waste', axis= 1)  #feature of the dataset
y = data['actual_food_waste']

#train test split the data
from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)
# print(X_train)
# print(y_train)

#build pipeline
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

num_attribs = ['day_of_week','expected_people','food_prepared','previous_day_consumption','avg_consumption_last_7_days','temperature_c','holiday','special_event','predicted_demand','day_of_month','month','week_of_year']
cat_attribs = ['meal_type','menu']


def create_preprocessor():
    num_pipeline = Pipeline([
        ("immpute", SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())

    ])
    cat_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy='most_frequent')),
        ("encoded", OneHotEncoder(handle_unknown= 'ignore'))

    ])
    preprocessor = ColumnTransformer([
        ("num",num_pipeline,num_attribs),
        ("cat", cat_pipeline,cat_attribs)
    ])


    return preprocessor

from sklearn.linear_model import LinearRegression

model = Pipeline([
    ("classifier", create_preprocessor()),
    ("model", LinearRegression())
])

model.fit(X_train,y_train)

predict = model.predict(X_train)
print(predict)

#lets build the model
# preprocessor = create_preprocessor()

# X_train_processed = preprocessor.fit_transform(X_train)
# #print(X_train_processed)

# from sklearn.linear_model import LinearRegression
# model = LinearRegression()
# model.fit(X_train_processed,y_train)

# y_train_preds = model.predict(X_train_processed)
# #print(y_train_preds)

# x_test_processed = preprocessor.fit_transform(X_test)
# y_test_pred = model.predict(x_test_processed)
# print(y_test_pred)
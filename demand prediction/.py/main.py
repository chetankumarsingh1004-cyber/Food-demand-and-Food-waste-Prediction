import pandas as pd

df = pd.read_csv("demand_prediction.csv")
#print(df)

#lets do feature eng
df["date"] = pd.to_datetime(df["date"])

df["day_of_week"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)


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

#this will give you train test split
num_attribs =['day_of_week','expected_people','previous_day_consumption','avg_consumption_last_7_days','previous_week_same_day_consumption','temperature_c','holiday','special_event','day_of_month','month','week_of_year']
cat_attribs=['menu','meal_type']

#now lets make pipeline
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def create_preprocessor():
    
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

from sklearn.linear_model import LinearRegression
model = Pipeline([
    ('preprocessor', create_preprocessor()),
    ('model',LinearRegression())
 ])
model.fit(X_train,y_train)

# full_pipeline = Pipeline.fit_transform(X_train)
# model = 
# model.fit(full_pipeline, y_train)


X_train_processed = model.named_steps['preprocessor'].transform(X_train)
print(X_train_processed)

prediction = model.predict(X_train)
print(prediction)










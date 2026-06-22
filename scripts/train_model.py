# imports all library 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 
from scipy import stats 
from sklearn.preprocessing import LabelEncoder,OneHotEncoder,RobustScaler
from sklearn.model_selection import train_test_split
from parsefun import parse_sqft
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import pickle


import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_path = os.path.join(BASE_DIR, "data", "Bangalore house data.csv")

# load datasets 
df = pd.read_csv(csv_path)


# cleaning of string cols 
for x in ['society','location','area_type']:
    df[x] = df[x].str.replace(r"[^\w\s]","",regex=True).str.strip()

# total sqft 
df['total_sqft'] = df['total_sqft'].apply(parse_sqft)
df = df.drop(columns=['size'])
df['society'] = df.groupby("location")["society"].transform(
    lambda x : x.fillna(x.mode().iloc[0] if not x.mode().empty else np.nan)
)
df = df.dropna()
df = df.reset_index(drop=True)
print(df.shape)

number_for_outlier = ['total_sqft','price']

for x in number_for_outlier:
    z = np.abs(stats.zscore(df[x]))
    df = df[z <= 3]

le = LabelEncoder()
df['area_type'] = le.fit_transform(df['area_type'])

# low cardinality columns only  add more if 
# nunique < ~20

low_cardinality = ['availability']

ohe = OneHotEncoder(sparse_output=False,handle_unknown='ignore')

for cols in low_cardinality:
    if df[cols].nunique()<=20:
        encoded = ohe.fit_transform(df[[cols]])

        encoded_df = pd.DataFrame(
            encoded,columns=ohe.get_feature_names_out([cols]),
            index =df.index
        )

        df = pd.concat([df,encoded_df],axis=1)
        df = df.drop(columns=[cols])
    else:
        print("Skipped")
        df = df.drop(columns='availability')


cols = ['location','society']

target_map = {}

for col in cols:
    target_map[col] = df.groupby(col)['price'].mean()
    df[col+'_Enc'] = df[col].map(target_map[col])

corr_with_price = df.corr(numeric_only=True)['price'].sort_values(ascending=False)


low_corr_features = corr_with_price[
    corr_with_price<0.05
].index

df.drop(columns=low_corr_features,inplace=True)

# feacture selections 
x = df.drop(['price','location','society'],axis=1)
y = df['price']

# spliting into train and test 
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2, random_state=42)

Scaler = RobustScaler()

nums_cols = x_train.select_dtypes(include=[np.number]).columns.tolist()

x_train[nums_cols] = Scaler.fit_transform(x_train[nums_cols])

x_test[nums_cols] = Scaler.transform(x_test[nums_cols])

lr = LinearRegression()
lr.fit(x_train,y_train)



import pickle

models_dir = os.path.join(BASE_DIR, "models")

# save the model 
pickle.dump(lr,open(os.path.join(models_dir, 'model.pkl'),'wb'))

# save scaler 
pickle.dump(Scaler,open(os.path.join(models_dir, 'scaler.pkl'),'wb'))

# save feacutes name 
pickle.dump(x.columns.tolist(),open(os.path.join(models_dir, "features.pkl"),"wb"))

# save target encoding maps 
pickle.dump(
    target_map["location"].to_dict(),
    open(os.path.join(models_dir, "location_map.pkl"),'wb')
)

pickle.dump(
    target_map["society"].to_dict(),
    open(os.path.join(models_dir, "society_map.pkl"),'wb')
)







# # imports all library 
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt 

# import pickle

# import seaborn as sns 
# from scipy import stats 
# from sklearn.preprocessing import LabelEncoder,OneHotEncoder,RobustScaler
# from sklearn.model_selection import train_test_split
# from parsefun import parse_sqft
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

# # load datasets 
# df = pd.read_csv(r"C:\Users\panke\House Prediction\Bangalore  house data.csv")


# # cleaning of string cols 
# for x in ['society','location','area_type']:
#     df[x] = df[x].str.replace(r"[^\w\s]","",regex=True).str.strip()

# # total sqft 
# df['total_sqft'] = df['total_sqft'].apply(parse_sqft)
# df = df.drop(columns=['size'])
# df['society'] = df.groupby("location")["society"].transform(
#     lambda x : x.fillna(x.mode().iloc[0] if not x.mode().empty else np.nan)
# )
# df = df.dropna()
# df = df.reset_index(drop=True)
# print(df.shape)

# number_for_outlier = ['total_sqft','price']

# for x in number_for_outlier:
#     z = np.abs(stats.zscore(df[x]))
#     df = df[z <= 3]

# le = LabelEncoder()
# df['area_type'] = le.fit_transform(df['area_type'])

# # low cardinality columns only  add more if 
# # nunique < ~20

# low_cardinality = ['availability']

# ohe = OneHotEncoder(sparse_output=False,handle_unknown='ignore')

# for cols in low_cardinality:
#     if df[cols].nunique()<=20:
#         encoded = ohe.fit_transform(df[[cols]])

#         encoded_df = pd.DataFrame(
#             encoded,columns=ohe.get_feature_names_out([cols]),
#             index =df.index
#         )

#         df = pd.concat([df,encoded_df],axis=1)
#         df = df.drop(columns=[cols])
#     else:
#         print("Skipped")
#         df = df.drop(columns='availability')


# # print(df.info())

# cols = ['location','society']

# target_map = {}

# for col in cols:
#     target_map[col] = df.groupby(col)['price'].mean()
#     df[col+'_Enc'] = df[col].map(target_map[col])

# # Correlation with price
# corr_with_price = df.corr(numeric_only=True)['price'].sort_values(ascending=False)

# # print(corr_with_price)

# low_corr_features = corr_with_price[
#     corr_with_price <  0.05
# ].index 

# df.drop(columns = low_corr_features,inplace=True)


# # Feature selection and splitting the dataset into independent and dependent variables

# x = df.drop(columns=['price', 'location', 'society'])
# y = df['price']

# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Scaler = RobustScaler()

# nums_cols = x.select_dtypes(include=[np.number]).columns.tolist()

# x_train[nums_cols] = Scaler.fit_transform(x_train[nums_cols])
# x_test[nums_cols] = Scaler.transform(x_test[nums_cols])

# lr = LinearRegression()
# lr.fit(x_train,y_train)


# pickle.dump(lr,open('model.pkl','wb'))

# #Save Scaler 

# pickle.dump(Scaler,open('scaler.pkl','wb'))

# # Save Target Encoding Mappings
# pickle.dump(x.columns.tolist(),open('feature.pkl','wb'))

# # Save Target Encoding Mappings
# pickle.dump(target_map['location'],open('location.pkl','wb'))
# pickle.dump(target_map['society'],open('society.pkl','wb'))





# # y_pred = lr.predict(x_test)
# # print("R2 Score of Linear Regression Model : ",r2_score(y_test,y_pred))

# # rmse = np.sqrt(mean_squared_error(y_test,y_pred))
# # print("Root Mean Squared Error : ",(rmse/y.mean()))


# # # Plot 
# # plt.figure(figsize=(10,8))
# # plt.scatter(y_test,y_pred)
# # plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
# # # plt.xlabel('Actual')
# # # plt.ylabel('Predicted')
# # # plt.title('Linear Regression: Actual vs Predicted')
# # plt.show()
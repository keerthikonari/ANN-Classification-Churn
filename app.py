import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pickle
import streamlit as st





model=tf.keras.models.load_model('model.h5')

with open('label_encoder.pkl', 'rb') as file:
    label_encoder = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

with open('one_hot.pkl', 'rb') as file:
    one_hot = pickle.load(file)
    
    
## stream lit app
st.title('Customer Churn Prediction')
geography=st.selectbox('Geography',one_hot.categories_[0])
gender=st.selectbox('Gender',label_encoder.classes_)
age=st.slider('Age',18,92)
balance=st.number_input('Balance')
credit_score=st.number_input('Credit Score')
estimated_salary=st.number_input('Estimated Salary')
tenure=st.slider('Tenure',0,10)
num_of_products=st.slider('Number of Products',1,4)
has_cr_card=st.selectbox('Has Credit Card',[0,1])
is_active_member=st.selectbox("Is Active Member",[0,1])

# prepare the input data
input_data=pd.DataFrame({
    'CreditScore': [credit_score],
    'Geography': [geography],
    'Gender': [gender],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]

    
})
# Encode Gender
input_data['Gender'] = label_encoder.transform(input_data['Gender'])

# Encode Geography
geo_encoded = one_hot.transform(input_data[['Geography']])

geo_encoded_df = pd.DataFrame(
    geo_encoded.toarray(),
    columns=one_hot.get_feature_names_out(['Geography'])
)
    

input_data = pd.concat(
    [input_data.drop('Geography', axis=1), geo_encoded_df],
    axis=1
)





if st.button('Predict Churn'):
    input_scaled = scaler.transform(input_data)
    
    prediction = model.predict(input_scaled)

    if prediction[0][0] > 0.5:
        st.error('Customer is likely to leave the bank!')
    else:
        st.success('Customer is likely to stay with the bank!')







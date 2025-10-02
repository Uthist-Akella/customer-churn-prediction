import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import os

from src.utils import save_object

class DataTransformation:
    def __init__(self):
        self.preprocessor_obj_path = os.path.join('artifacts', 'preprocessor.pkl')

    def get_data_transformer_object(self):
        numeric_features = ['MonthlyCharges', 'TotalCharges']
        categorical_features = [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService',
            'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
            'Contract', 'PaperlessBilling', 'PaymentMethod', 'Tenure Cohort'
        ]
        
        numeric_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer([
            ('num_pipeline', numeric_pipeline, numeric_features),
            ('cat_pipeline', categorical_pipeline, categorical_features)
        ])
        return preprocessor

    def initiate_data_transformation(self, raw_df):
        try:
            raw_df['TotalCharges'] = pd.to_numeric(raw_df['TotalCharges'], errors='coerce')
            
            def cohort(tenure):
                if tenure < 13: return '0-12 Months'
                elif tenure < 25: return '12-24 Months'
                elif tenure < 49: return '24-48 Months'
                else: return "Over 48 Months"
            raw_df['Tenure Cohort'] = raw_df['tenure'].apply(cohort)
            
            X = raw_df.drop(columns=['Churn', 'customerID', 'tenure'])
            y = raw_df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=101)
            
            preprocessor_obj = self.get_data_transformer_object()
            
            X_train_processed = preprocessor_obj.fit_transform(X_train)
            X_test_processed = preprocessor_obj.transform(X_test)
            
            train_arr = np.c_[X_train_processed, np.array(y_train)]
            test_arr = np.c_[X_test_processed, np.array(y_test)]
            
            save_object(
                file_path=self.preprocessor_obj_path,
                obj=preprocessor_obj
            )
            
            return (train_arr, test_arr, self.preprocessor_obj_path)
        except Exception as e:
            raise e
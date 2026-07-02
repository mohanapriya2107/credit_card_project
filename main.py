import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import sys
import os
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder
from imblearn.over_sampling import SMOTE

from random_sample import missing_values_handle
from var_outlier import transformation
from feature_selection import column_selection
from all_models import feature_scaling


import warnings
warnings.filterwarnings("ignore")
import log_code

from log_code import setup_logging
logger=setup_logging("main")


class CreditCard:
    def __init__(self,path):
        try:
            self.path=path
            self.df=pd.read_csv(path)
            logger.info(self.df.shape)
            logger.info(self.df.isnull().sum())
            logger.info(self.df.tail(5))
            self.df=self.df.drop([150000,150001],axis=0)
            logger.info(self.df.columns)
            self.df=self.df.drop(['MonthlyIncome.1'], axis=1)
            logger.info(self.df.isnull().sum())
            for i in self.df.columns:
                if self.df[i].isnull().sum()>0:
                    print(i)
                    print(self.df[i].dtype)
            self.df['NumberOfDependents']=pd.to_numeric(self.df['NumberOfDependents'])
            logger.info(self.df['Good_Bad'].unique())
            self.df['Good_Bad']=self.df['Good_Bad'].map({"Good":1,"Bad":0}).astype(int)
            logger.info(self.df)
            self.X=self.df.iloc[:,:-1]
            self.y=self.df.iloc[:,-1]
            logger.info(f"Length of X: {len(self.X)}")
            logger.info(f"X columns are:{self.X.columns}")
            self.X_train,self.X_test,self.y_train,self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=23)
            logger.info(self.X_train.shape)
            logger.info(self.X_test.shape)
            logger.info(self.y_train.shape)
            logger.info(self.y_test.shape)
        except Exception as e:
            er_ty,er_msg,er_line=sys.exc_info()
            logger.info(f"Error occured due to {er_ty} and Error msg:{er_msg} in line {er_line.tb_lineno}")
    def handle_missing_values(self):
        try:
            logger.info("Before handling data:")
            logger.info(self.X_train.isnull().sum())
            logger.info(self.X_test.isnull().sum())
            self.X_train,self.X_test=missing_values_handle(self.X_train,self.X_test)
            logger.info("After handling data:")
            logger.info(self.X_train.isnull().sum())
            logger.info(self.X_test.isnull().sum())
        except Exception as e:
            er_ty,er_msg,er_line=sys.exc_info()
            logger.info(f"Error occured due to {er_ty} and Error msg:{er_msg} in line {er_line.tb_lineno}")
    def data_separation(self):
        try:
            logger.info("Before separation:")
            logger.info(self.X_train.shape)
            logger.info(self.X_test.shape)
            logger.info(self.X_train.info())
            self.X_train_num=self.X_train.select_dtypes(exclude="str")
            self.X_train_cat=self.X_train.select_dtypes(include="str")
            self.X_test_num=self.X_test.select_dtypes(exclude="str")
            self.X_test_cat=self.X_test.select_dtypes(include="str")
            logger.info("Before separation:")
            logger.info(self.X_train_num.shape)
            logger.info(self.X_test_num.shape)
            logger.info(self.X_train_cat.shape)
            logger.info(self.X_test_cat.shape)
            logger.info("=========Train data details===========")
            logger.info(f"Train Numerical columns : {len(self.X_train_num.columns)} : \n : {self.X_train_num.columns}")
            logger.info(f"Train Categorical columns : {len(self.X_train_cat.columns)} : \n : {self.X_train_cat.columns}")
            logger.info("=========Test data details===========")
            logger.info(f"Test Numerical columns : {len(self.X_test_num.columns)} : \n : {self.X_test_num.columns}")
            logger.info(
                f"Test Categorical columns : {len(self.X_test_cat.columns)} : \n : {self.X_test_cat.columns}")
        except Exception as e:
            er_ty,er_msg,er_line=sys.exc_info()
            logger.info(f"Error occured due to {er_ty} and Error msg:{er_msg} in line {er_line.tb_lineno}")
    def vt_outlier(self):
        try:
            logger.info(f"=====Train Dataset======")
            logger.info(f"{self.X_train_num.shape} : \n : {self.X_train_num.columns}")
            logger.info(f"=====Test Dataset======")
            logger.info(f"{self.X_test_num.shape} : \n : {self.X_test_num.columns}")
            self.X_train_num, self.X_test_num = transformation(self.X_train_num, self.X_test_num)
            logger.info(f"=====Train Dataset VT Outlier ======")
            logger.info(
                f"{self.X_train_num.shape} : \n : {self.X_train_num.columns} : \n : {self.X_train_num.isnull().sum()}")
            logger.info(f"=====Test Dataset VT Outlier ======")
            logger.info(
                f"{self.X_test_num.shape} : \n : {self.X_test_num.columns} : \n : {self.X_test_num.isnull().sum()}")
        except Exception as e:
            er_ty,er_msg,er_line=sys.exc_info()
            logger.info(f"Error occured due to {er_ty} and Error msg:{er_msg} in line {er_line.tb_lineno}")
    def fs(self):
        try:
            logger.info("Before Feature Selection:")
            logger.info(f"=====Train Dataset======")
            logger.info(f"Training data shape is {self.X_train_num.shape} : \n Training columns are: \n{self.X_train_num.columns}")
            logger.info(f"=====Test Dataset======")
            logger.info(f"Testing data shape is {self.X_test_num.shape} : \n Testing columns are: \n: {self.X_test_num.columns}")
            self.X_train_num,self.X_test_num=column_selection(self.X_train_num,self.X_test_num,self.y_train,self.y_test)
            logger.info("After Feature Selection:")
            logger.info(f"=====Train Dataset======")
            logger.info(f"Training data shape is {self.X_train_num.shape} : \n Training columns are: \n{self.X_train_num.columns}")
            logger.info(f"{self.X_train_num.isnull().sum()}")
            logger.info(f"=====Test Dataset======")
            logger.info(f"Testing data shape is {self.X_test_num.shape} : \n Testing columns are: \n: {self.X_test_num.columns}")
            logger.info(f"{self.X_test_num.isnull().sum()}")
        except Exception as e:
            er_ty,er_msg,er_line=sys.exc_info()
            logger.info(f"Error occured due to {er_ty} and Error msg:{er_msg} in line {er_line.tb_lineno}")

    def cat_to_num(self):
        try:
            #Nominal Data

            logger.info("Before One hot Encoding:")
            logger.info(f"=====Train Dataset======")
            logger.info(f"Training data shape is {self.X_train_cat.shape} : \n Training columns are: \n{self.X_train_cat.columns}")
            logger.info(f"=====Test Dataset======")
            logger.info(f"Testing data shape is {self.X_test_cat.shape} : \n Testing columns are: \n{self.X_test_cat.columns}")
            one_hot=OneHotEncoder(drop="first")
            one_hot.fit(self.X_train_cat[['Gender', 'Region']])
            result_1=one_hot.transform(self.X_train_cat[['Gender', 'Region']]).toarray()
            result_2=one_hot.transform(self.X_test_cat[['Gender', 'Region']]).toarray()
            t1=pd.DataFrame(data=result_1,columns=one_hot.get_feature_names_out())
            t2=pd.DataFrame(data=result_2,columns=one_hot.get_feature_names_out())
            self.X_train_cat.reset_index(drop=True, inplace=True)
            self.X_test_cat.reset_index(drop=True, inplace=True)
            t1.reset_index(drop=True, inplace=True)
            t2.reset_index(drop=True, inplace=True)

            self.X_train_cat=pd.concat([self.X_train_cat,t1],axis=1)
            self.X_test_cat=pd.concat([self.X_test_cat,t2],axis=1)

            self.X_train_cat=self.X_train_cat.drop(['Gender', 'Region'], axis=1)
            self.X_test_cat=self.X_test_cat.drop(['Gender', 'Region'], axis=1)

            logger.info("After One hot Encoding:")
            logger.info(f"=====Train Dataset======")
            logger.info(
                f"Training data shape is {self.X_train_cat.shape} : \n Training columns are: \n{self.X_train_cat.columns}")
            logger.info(f"=====Test Dataset======")
            logger.info(
                f"Testing data shape is {self.X_test_cat.shape} : \n Testing columns are: \n{self.X_test_cat.columns}")


            #Ordinal Data

            ord=OrdinalEncoder()
            ord.fit(self.X_train_cat[['Rented_OwnHouse', 'Occupation', 'Education']])
            result_3=ord.transform(self.X_train_cat[['Rented_OwnHouse', 'Occupation', 'Education']])
            result_4=ord.transform(self.X_test_cat[['Rented_OwnHouse', 'Occupation', 'Education']])

            t3=pd.DataFrame(data=result_3,columns=ord.get_feature_names_out()+"_res")
            t4=pd.DataFrame(data=result_4,columns=ord.get_feature_names_out()+"_res")

            self.X_train_cat.reset_index(drop=True, inplace=True)
            self.X_test_cat.reset_index(drop=True, inplace=True)
            t3.reset_index(drop=True, inplace=True)
            t4.reset_index(drop=True, inplace=True)

            self.X_train_cat=pd.concat([self.X_train_cat,t3],axis=1)
            self.X_test_cat=pd.concat([self.X_test_cat,t4],axis=1)

            self.X_train_cat=self.X_train_cat.drop(['Rented_OwnHouse', 'Occupation', 'Education'], axis=1)
            self.X_test_cat = self.X_test_cat.drop(['Rented_OwnHouse', 'Occupation', 'Education'], axis=1)

            logger.info("After Ordinal Encoding:")
            logger.info(f"=====Train Dataset======")
            logger.info(
                f"Training data shape is {self.X_train_cat.shape} : \n Training columns are: \n{self.X_train_cat.columns}")
            logger.info(f"=====Test Dataset======")
            logger.info(
                f"Testing data shape is {self.X_test_cat.shape} : \n Testing columns are: \n{self.X_test_cat.columns}")

            self.X_train_num.reset_index(drop=True, inplace=True)
            self.X_test_num.reset_index(drop=True, inplace=True)
            self.X_train_cat.reset_index(drop=True, inplace=True)
            self.X_test_cat.reset_index(drop=True, inplace=True)

            #Merging both Numerical and Categorical columns
            self.final_training_data=pd.concat([self.X_train_num,self.X_train_cat],axis=1)
            self.final_testing_data=pd.concat([self.X_test_num,self.X_test_cat],axis=1)

            logger.info("After Merging Numerical and Categorical Data:")
            logger.info(f"=====Train Dataset======")
            logger.info(f"The shape of Training Data set is :{self.final_training_data.shape}")
            logger.info(f"The columns in Training Dataset is:{self.final_training_data.columns}")
            logger.info(f"First 5 columns of training Dataset is:{self.final_training_data.iloc[:,:5]}")
            logger.info(f"Is null values present or not:{self.final_training_data.isnull().sum()}")

            logger.info(f"=====Test Dataset======")
            logger.info(f"The shape of Testing Data set is :{self.final_testing_data.shape}")
            logger.info(f"The columns in Testing Dataset is:{self.final_testing_data.columns}")
            logger.info(f"First 5 columns of testing Dataset is:{self.final_testing_data.iloc[:, :5]}")
            logger.info(f"Is null values present or not:{self.final_testing_data.isnull().sum()}")


        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.info(f"Error occured due to {er_ty} and Error msg:{er_msg} in line {er_line.tb_lineno}")

    def data_balancing(self):
        try:
            logger.info(f"No.of Good Columns:{sum(self.y_train==1)}")
            logger.info(f"No.of Bad Columns:{sum(self.y_train==0)}")
            logger.info(f"{self.y_train.shape}")
            logger.info(f"========Training Dataset Size before Data Balancing========")
            logger.info(f"The shape of training Dataset is:{self.final_training_data.shape}")
            s=SMOTE(random_state=42)
            self.final_training_data_balanced,self.y_train_balanced=s.fit_resample(self.final_training_data,self.y_train)
            logger.info(f"No.of Good Columns:{sum(self.y_train_balanced == 1)}")
            logger.info(f"No.of Bad Columns:{sum(self.y_train_balanced == 0)}")
            logger.info(f"{self.y_train.shape}")
            logger.info(f"========Training Dataset Size after Data Balancing========")
            logger.info(f"The shape of training Dataset is:{self.final_training_data_balanced.shape}")
            feature_scaling(self.final_training_data_balanced, self.y_train_balanced, self.final_testing_data,
                            self.y_test)


        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            logger.info(f"Error occured due to {er_ty} and Error msg:{er_msg} in line {er_line.tb_lineno}")

cc=CreditCard("C:\\Users\\mpriy\\Downloads\\CreditCard\\creditcard.csv")
cc.handle_missing_values()
cc.data_separation()
cc.vt_outlier()
cc.fs()
cc.cat_to_num()
cc.data_balancing()
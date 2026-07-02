import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
from scipy.stats import pearsonr
from sklearn.feature_selection import VarianceThreshold
from log_code import setup_logging
logger = setup_logging("feature_selection")

def column_selection(X_train,X_test,y_train,y_test):
    try:
        logger.info(f"Before Constant Technique")
        logger.info(f"Shape: {X_train.shape}, Columns: {X_train.columns}")
        logger.info(f"Shape: {X_test.shape}, Columns: {X_test.columns}")
        #Constant Technique
        const_reg=VarianceThreshold(threshold=0.0)
        const_reg.fit(X_train)
        # logger.info(f"Bad columns: {X_train.columns[~const_reg.get_support()]}")
        # logger.info(f"Good columns: {X_train.columns[const_reg.get_support()]}")
        X_train=X_train.drop(['NPA Status_yeo_trim', 'NumberOfTime30-59DaysPastDueNotWorse_yeo_trim',
       'NumberOfTimes90DaysLate_yeo_trim',
       'NumberOfTime60-89DaysPastDueNotWorse_yeo_trim'],axis=1)
        X_test=X_test.drop(['NPA Status_yeo_trim', 'NumberOfTime30-59DaysPastDueNotWorse_yeo_trim',
       'NumberOfTimes90DaysLate_yeo_trim',
       'NumberOfTime60-89DaysPastDueNotWorse_yeo_trim'],axis=1)
        logger.info(f"After Constant Technique")
        logger.info(f"Shape: {X_train.shape}, Columns: {X_train.columns}")
        logger.info(f"Shape: {X_test.shape}, Columns: {X_test.columns}")

        #Quasi Constant Technique
        quasi_const=VarianceThreshold(threshold=0.1)
        quasi_const.fit(X_train)
        # logger.info(f"Bad columns: {X_train.columns[~quasi_const.get_support()]}")
        # logger.info(f"Good columns: {X_train.columns[quasi_const.get_support()]}")
        X_train=X_train.drop(['RevolvingUtilizationOfUnsecuredLines_yeo_trim', 'NumberOfDependents_rand_yeo_trim'],axis=1)
        X_test=X_test.drop(['RevolvingUtilizationOfUnsecuredLines_yeo_trim', 'NumberOfDependents_rand_yeo_trim'],axis=1)
        logger.info("After Quasi Constant Technique")
        logger.info(f"Shape: {X_train.shape}, Columns: {X_train.columns}")
        logger.info(f"Shape: {X_test.shape}, Columns: {X_test.columns}")


        #Hypothesis Testing
        logger.info(X_train.columns)
        values=[]
        for i in X_train.columns:
            values.append(pearsonr(X_train[i],y_train))
        values_array=np.array(values)
        p_value=pd.Series(values_array[:,1],index=X_train.columns)

        # plt.figure(figsize=(5,3))
        # p_value.plot(kind='bar')
        # plt.legend(loc=0)
        # plt.show()

        X_train = X_train.drop(['DebtRatio_yeo_trim'], axis=1)
        X_test = X_test.drop(['DebtRatio_yeo_trim'], axis=1)
        logger.info("After Hypothesis Testing")
        logger.info(f"Shape: {X_train.shape}, Columns: {X_train.columns}")
        logger.info(f"Shape: {X_test.shape}, Columns: {X_test.columns}")

        return X_train,X_test

    except Exception as e:
        er_ty, er_msg, er_line = sys.exc_info()
        logger.info(f"Error occured due to {er_ty} and Error msg:{er_msg} in line {er_line.tb_lineno}")
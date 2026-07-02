import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

from log_code import setup_logging
logger = setup_logging("random_sample")



def missing_values_handle(X_train,X_test):
    try:
        for i in X_train.columns:
            if X_train[i].isnull().sum()>0:
                X_train[i+"_rand"]=X_train[i].copy()
                s=X_train[i].dropna().sample(X_train[i].isnull().sum(),random_state=42)
                s.index=X_train[X_train[i].isnull()].index
                X_train.loc[X_train[i].isnull(),i+"_rand"]=s
                X_train=X_train.drop([i],axis=1)
        for i in X_test.columns:
            if X_test[i].isnull().sum()>0:
                X_test[i+"_rand"]=X_test[i].copy()
                s=X_test[i].dropna().sample(X_test[i].isnull().sum(),random_state=42)
                s.index=X_test[X_test[i].isnull()].index
                X_test.loc[X_test[i].isnull(),i+"_rand"]=s
                X_test=X_test.drop([i],axis=1)
        return X_train,X_test
    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")
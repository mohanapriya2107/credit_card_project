import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import sys

from log_code import setup_logging
logger=setup_logging("var_outlier")

def transformation(X_train,X_test):
    try:
        # for i in X_train.columns:
        #     plt.figure(figsize=(5,3))
        #     X_train[i].plot(kind='kde',label=i)
        #     plt.title(i)
        #     plt.show()
        # for i in X_train.columns:
        #     plt.figure(figsize=(5,3))
        #     sns.boxplot(x=X_train[i])
        #     plt.title(i)
        #     plt.show()
        for i in X_train.columns:
            X_train[i+"_yeo"],lam_value=stats.yeojohnson(X_train[i])
            X_test[i+"_yeo"],lam_value=stats.yeojohnson(X_test[i])
            X_train = X_train.drop([i], axis=1)
            X_test = X_test.drop([i], axis=1)
            iqr=X_train[i+"_yeo"].quantile(0.75)-X_train[i+"_yeo"].quantile(0.25)
            upper_limit=X_train[i+"_yeo"].quantile(0.75)+(1.5*iqr)
            lower_limit=X_train[i+"_yeo"].quantile(0.25)-(1.5*iqr)
            X_train[i+"_yeo_trim"]=np.where(X_train[i+"_yeo"]>upper_limit,upper_limit,np.where(X_train[i+"_yeo"]<lower_limit,lower_limit,X_train[i+"_yeo"]))
            X_test[i+"_yeo_trim"]=np.where(X_test[i+"_yeo"]>upper_limit,upper_limit,np.where(X_test[i+"_yeo"]<lower_limit,lower_limit,X_test[i+"_yeo"]))

            X_train=X_train.drop([i+"_yeo"],axis=1)
            X_test=X_test.drop([i+"_yeo"],axis=1)

        # for i in X_train.columns:
        #     plt.figure(figsize=(5,3))
        #     sns.boxplot(x=X_train[i])
        #     plt.title(i)
        #     plt.show()

        logger.info(f"=====Train Dataset After Logic ======")
        logger.info(f"{X_train.shape} : \n : {X_train.columns}")
        logger.info(f"=====Test Dataset After Logic======")
        logger.info(f"{X_test.shape} : \n : {X_test.columns}")

        return X_train,X_test
    except Exception as e:
        er_ty, er_msg, er_lineno = sys.exc_info()
        logger.info(f"Error in line no : {er_lineno.tb_lineno} : due to : {er_ty} : reason : {er_msg}")



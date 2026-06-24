import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
from scipy.stats import skew
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import Ridge, RidgeCV
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. 读取数据与基础设置
# ==========================================
try:
    # 尝试读取本地文件，如果报错请检查文件名
    train_data = pd.read_csv("train.csv")
    test_data = pd.read_csv("test.csv")
except FileNotFoundError:
    print("错误：找不到 train.csv 或 test.csv，请确保文件在当前目录下。")
    exit()

# 保存 ID
train_ID = train_data['Id']
test_ID = test_data['Id']

# 删除 ID 列，因为它不参与训练
train_data.drop("Id", axis=1, inplace=True)
test_data.drop("Id", axis=1, inplace=True)

# 目标变量处理 (Log Transform)
y_train = np.log1p(train_data["SalePrice"].values)
train_data.drop("SalePrice", axis=1, inplace=True)

ntrain = train_data.shape[0]
ntest = test_data.shape[0]

# 合并数据集以便统一处理
all_data = pd.concat((train_data, test_data)).reset_index(drop=True)

# ==========================================
# 2. 特征工程与清洗 (关键修复区域)
# ==========================================

# 2.1 处理缺失值 (根据比赛经验填充)
all_data["PoolQC"] = all_data["PoolQC"].fillna("None")
all_data["MiscFeature"] = all_data["MiscFeature"].fillna("None")
all_data["Alley"] = all_data["Alley"].fillna("None")
all_data["Fence"] = all_data["Fence"].fillna("None")
all_data["FireplaceQu"] = all_data["FireplaceQu"].fillna("None")

for col in ("GarageType", "GarageFinish", "GarageQual", "GarageCond"):
    all_data[col] = all_data[col].fillna("None")

for col in ("GarageYrBlt", "GarageArea", "GarageCars"):
    all_data[col] = all_data[col].fillna(0)

for col in ("BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath"):
    all_data[col] = all_data[col].fillna(0)

all_data["MasVnrType"] = all_data["MasVnrType"].fillna("None")
all_data["MasVnrArea"] = all_data["MasVnrArea"].fillna(0)

all_data["MSZoning"] = all_data["MSZoning"].fillna(all_data["MSZoning"].mode()[0])
all_data["Functional"] = all_data["Functional"].fillna("Typ")
all_data["Electrical"] = all_data["Electrical"].fillna(all_data["Electrical"].mode()[0])
all_data["KitchenQual"] = all_data["KitchenQual"].fillna(all_data["KitchenQual"].mode()[0])
all_data["Exterior1st"] = all_data["Exterior1st"].fillna(all_data["Exterior1st"].mode()[0])
all_data["Exterior2nd"] = all_data["Exterior2nd"].fillna(all_data["Exterior2nd"].mode()[0])
all_data["SaleType"] = all_data["SaleType"].fillna(all_data["SaleType"].mode()[0])
all_data["MSSubClass"] = all_data["MSSubClass"].fillna("None")
all_data["LotFrontage"] = all_data.groupby("Neighborhood")["LotFrontage"].transform(lambda x: x.fillna(x.median()))

# 2.2 类型转换 (修复之前的 TypeError)
# 将 MSSubClass 转换为字符串，因为它代表类别而非数值大小
all_data['MSSubClass'] = all_data['MSSubClass'].apply(str)

# 2.3 构造新特征
all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
all_data['HouseAge'] = all_data['YrSold'] - all_data['YearBuilt']

# 2.4 独热编码 (One-Hot Encoding)
all_data = pd.get_dummies(all_data)

# ==========================================
# 3. 划分数据集
# ==========================================
train = all_data[:ntrain].copy()
test = all_data[ntrain:].copy()

# 计算偏度并进行 Log 变换 (针对数值型特征)
numeric_feats = train.dtypes[train.dtypes != "object"].index

# 【关键修复】：在计算偏度前，强制转为数字并填充 NaN，防止报错
skewed_feats = train[numeric_feats].apply(lambda x: skew(x.dropna())).sort_values(ascending=False)
skewness = pd.DataFrame({'Skew': skewed_feats})
skewed_features = skewness[abs(skewness) > 0.75].index

for feat in skewed_features:
    train[feat] = np.log1p(train[feat])
    test[feat] = np.log1p(test[feat])

# ==========================================
# 4. 模型定义与训练
# ==========================================

# --- 辅助函数：清理数据中的 Inf 和 NaN (专为 Ridge 准备) ---
def clean_data_for_ridge(df):
    # 1. 将 inf 替换为 NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    # 2. 用中位数填充 NaN (Ridge 不能接受 NaN)
    df = df.fillna(df.median())
    return df

# A. LightGBM
model_lgb = lgb.LGBMRegressor(
    objective='regression', num_leaves=5, learning_rate=0.05, n_estimators=720,
    max_bin=55, bagging_fraction=0.8, bagging_freq=5, feature_fraction=0.2319,
    feature_fraction_seed=9, bagging_seed=9, min_data_in_leaf=6, min_sum_hessian_in_leaf=11
)
model_lgb.fit(train, y_train)

# B. XGBoost
model_xgb = xgb.XGBRegressor(
    colsample_bytree=0.4603, gamma=0.0468, learning_rate=0.05, max_depth=3,
    min_child_weight=1.7817, n_estimators=2200, reg_alpha=0.4640, reg_lambda=0.8571,
    subsample=0.5213, silent=1, random_state=7, nthread=-1
)
model_xgb.fit(train, y_train)

# C. Ridge Regression (线性模型)
# 注意：这里传入的是清洗后的 train_cleaned
train_cleaned = clean_data_for_ridge(train)
model_ridge = Ridge(alpha=15)
model_ridge.fit(train_cleaned, y_train)

# ==========================================
# 5. 生成预测结果
# ==========================================
print("\n生成预测结果...")

# 分别预测
preds_lgb = model_lgb.predict(test)
preds_xgb = model_xgb.predict(test)

# 【关键修复】：预测前必须清洗测试集
test_cleaned = clean_data_for_ridge(test)
preds_ridge = model_ridge.predict(test_cleaned)

# 融合预测结果 (取平均值)
final_preds = (preds_lgb + preds_xgb + preds_ridge) / 3

# 还原对数变换 (Exp)
final_preds = np.expm1(final_preds)

# 生成提交文件
submission = pd.DataFrame({
    "Id": test_ID,
    "SalePrice": final_preds
})
submission.to_csv("submission.csv", index=False)
print("预测完成！已保存至 submission.csv")
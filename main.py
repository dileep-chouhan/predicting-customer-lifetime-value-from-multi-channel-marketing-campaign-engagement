import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
num_customers = 500
data = {
    'CustomerID': range(1, num_customers + 1),
    'EmailCampaignEngagement': np.random.randint(0, 10, size=num_customers),  # 0-9 engagement score
    'SocialMediaEngagement': np.random.randint(0, 10, size=num_customers),
    'PaidCampaignEngagement': np.random.randint(0, 10, size=num_customers),
    'CLV': np.random.randint(100, 10000, size=num_customers) # Customer Lifetime Value
}
df = pd.DataFrame(data)
# --- 2. Data Analysis and Feature Engineering ---
# Simple feature engineering: Sum of engagement across channels
df['TotalEngagement'] = df['EmailCampaignEngagement'] + df['SocialMediaEngagement'] + df['PaidCampaignEngagement']
# --- 3. Model Building ---
# Split data into features (X) and target (y)
X = df[['EmailCampaignEngagement', 'SocialMediaEngagement', 'PaidCampaignEngagement', 'TotalEngagement']]
y = df['CLV']
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)
# Make predictions on the test set
y_pred = model.predict(X_test)
# --- 4. Model Evaluation ---
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")
# --- 5. Visualization ---
# Visualize the relationship between total engagement and CLV
plt.figure(figsize=(8, 6))
sns.regplot(x='TotalEngagement', y='CLV', data=df)
plt.title('Total Engagement vs. Customer Lifetime Value')
plt.xlabel('Total Engagement Score')
plt.ylabel('Customer Lifetime Value')
plt.savefig('engagement_vs_clv.png')
print("Plot saved to engagement_vs_clv.png")
#Visualize feature importance (coefficients from linear regression)
feature_importance = pd.DataFrame({'Feature': X.columns, 'Importance': model.coef_})
feature_importance = feature_importance.sort_values(by='Importance', ascending=False)
plt.figure(figsize=(8,6))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title('Feature Importance')
plt.savefig('feature_importance.png')
print("Plot saved to feature_importance.png")
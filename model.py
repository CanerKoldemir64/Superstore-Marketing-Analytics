import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

def train_campaign_model(df):
    \"\"\"Predict response to marketing campaigns.\"\"\"
    X = df[['age', 'income', 'prior_purchases']]
    y = df['responded']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model
'''import pandas as pd
data={
    'TV':[230.1,44.5,17.2,151.5],
    'Radio':[37.8,39.3,45.9,41.3],
    'Newspaper':[69.2,45.1,69.3,58.5],
    'Sales':[22.1,10.4,12.0,16.5]
}
df=pd.DataFrame(data)
df.to_csv('advertising.csv',index=False)'''

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle
import os

# 1. Load data
data = pd.read_csv("advertising.csv")

# 2. Split features and target
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# 3. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Save the model to the backend directory for the API to use
backend_dir = "../backend"
os.makedirs(backend_dir, exist_ok=True)

with open(os.path.join(backend_dir, "model.pkl"), "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved successfully to backend/model.pkl!")
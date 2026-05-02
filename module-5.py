import pandas as pd 
import numpy as np 
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt



movie_df = pd.read_csv("TMDB_movie_dataset_v11.csv")

# removes movies with no budget or revenue
movie_df = movie_df[(movie_df['revenue'] > 0) & (movie_df['budget'] > 0)]

# extracts release month as a numeric value
movie_df['release_month'] = pd.to_datetime(movie_df['release_date'], errors="coerce").dt.month

#Extract and encode just the first genre
movie_df['genre_clean'] = movie_df['genres'].apply(lambda x: str(x).split(',')[0] if pd.notna(x) else 'Unknown')
movie_df['genre_clean'] = LabelEncoder().fit_transform(movie_df['genre_clean'])

# defines features and what we are predicting
features = ['budget', 'popularity', 'runtime', 'release_month', 'vote_average', 'genre_clean']
X = movie_df[features].dropna()
y = movie_df.loc[X.index, "revenue"]

# Train/test split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"R² Score: {r2_score(y_test, y_pred):.3f}")
print(f"RMSE: ${np.sqrt(mean_squared_error(y_test, y_pred)):,.0f}")


results = X_test.copy()
results["actual_revenue"] = y_test.values
results["predicted_revenue"] = y_pred
results["error"] = abs(results["actual_revenue"] - results["predicted_revenue"])
print(results.nlargest(5, "error")[["actual_revenue", "predicted_revenue", "error"]])


# Figures --> Box plt, linear regression plot
importance = model.feature_importances_

plt.figure(figsize=(8,5))
plt.barh(features, importance)
plt.xlabel("Importance")
plt.title("Feature Importance for Predicting Box Office Revenue")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, alpha=0.3)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], color="red", linewidth=2, label="Perfect Fit Line")

plt.xlabel("Actual Revenue")
plt.ylabel("predicted Revenue")
plt.title("Predicted vs Actual Revenue")
plt.tight_layout()
plt.show()


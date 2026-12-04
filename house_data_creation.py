
# Import required libraries
import numpy as np
import pandas as pd
from pathlib import Path

# Set random seed so the same dataset can be generated again
np.random.seed(42)

# Number of house records
n = 500

# Generate house-related input features
area_sqft = np.random.randint(600, 3001, n)
bedrooms = np.random.randint(1, 6, n)
house_age_years = np.random.randint(0, 31, n)
distance_to_city_km = np.round(
    np.random.uniform(1, 25, n), 2
)

# Generate some random variation in house prices
noise = np.random.normal(0, 8, n)

# Calculate house price using a sample pricing relationship
price_lakhs = (
    0.055 * area_sqft
    + 8 * bedrooms
    - 0.35 * house_age_years
    - 1.2 * distance_to_city_km
    + noise
)

# Prevent unrealistic negative prices
price_lakhs = np.maximum(price_lakhs, 15)

# Create the dataset
df = pd.DataFrame({
    "area_sqft": area_sqft,
    "bedrooms": bedrooms,
    "house_age_years": house_age_years,
    "distance_to_city_km": distance_to_city_km,
    "price_lakhs": np.round(price_lakhs, 2)
})

# Create the data folder if it does not exist
Path("data").mkdir(exist_ok=True)

# Save the dataset as a CSV file
df.to_csv("C:/Aiml_workshop_sit/Class_execution/day2_machinelearning/hours_regression/data/housing_data.csv", index=False)

print("Housing dataset created successfully!")
print("Dataset shape:", df.shape)
print(df.head())

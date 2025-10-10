## House Rent Prediction Using Linear Regression

### Overview

This project applies **Linear Regression** to predict **house rent prices** based on various property features.
The notebook walks through data preprocessing, exploratory data analysis (EDA), model building, and evaluation using standard regression metrics.

### Objectives

* Load and explore the **House Rent Dataset**
* Analyze key factors affecting rent (e.g., size, location, furnishing, etc.)
* Build a Linear Regression model to predict rent
* Evaluate the model’s accuracy using performance metrics

Dataset link: [House rent](https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset?select=House_Rent_Dataset.csv) 

App link: [House rent prediction app](https://houserentlinearregression-s79gqnkxsghptwexfpoad3.streamlit.app/)
### Tech Stack

* **Programming Language:** Python 3.8+
* **Libraries Used:**

  * `pandas` — data manipulation
  * `numpy` — numerical computations
  * `matplotlib`, `seaborn` — data visualization
  * `scikit-learn` — machine learning modeling and evaluation

### Steps Performed

1. **Data Loading & Inspection:** Import the dataset and inspect key attributes
2. **Data Cleaning:** Handle missing values and convert data types as needed
3. **Exploratory Data Analysis:** Visualize correlations, distributions, and trends
4. **Model Training:** Use `LinearRegression` from scikit-learn
5. **Model Evaluation:** Compute metrics like

   * Mean Squared Error (MSE)
   * Root Mean Squared Error (RMSE)
   * R² Score

### Results & Insights

* The model identifies key features that influence rent pricing
* Provides predictions for unseen data
* Visual comparisons between actual vs predicted rents

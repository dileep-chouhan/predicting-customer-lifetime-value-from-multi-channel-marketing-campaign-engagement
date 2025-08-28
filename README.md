# Predicting Customer Lifetime Value from Multi-Channel Marketing Campaign Engagement

## Overview

This project analyzes multi-channel marketing campaign engagement data to predict customer lifetime value (CLTV) and identify the most effective marketing channels and customer segments.  The analysis involves data cleaning, exploratory data analysis (EDA), feature engineering, and the development of a predictive model to forecast CLTV.  The results provide actionable insights for optimizing marketing spend and improving overall customer acquisition and retention strategies.

## Technologies Used

* Python 3
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

## How to Run

1. **Install Dependencies:**  Navigate to the project directory in your terminal and install the required Python libraries using pip:

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Script:** Execute the main script using:

   ```bash
   python main.py
   ```

## Example Output

The script will print key findings from the data analysis to the console, including descriptive statistics, model performance metrics (e.g., R-squared, RMSE), and insights into the relative effectiveness of different marketing channels.  Additionally, the script generates several visualization files (e.g., plots showing CLTV distribution, channel performance, and potentially feature importance) in the `output` directory.  These visualizations aid in understanding the relationships between different variables and the overall model performance.  Example output files might include `cltv_distribution.png`, `channel_performance.png`, etc.
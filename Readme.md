# Customer Churn Prediction using Logistic Regression

## Objective

The objective of this project is to predict whether a customer is likely to leave (churn) based on demographic information and service usage. Logistic Regression is used to build a binary classification model that helps identify customers who are at risk of churning.

---

## Dataset

**Dataset Name:** Telco Customer Churn Dataset

**Source:** Kaggle

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

---

## Libraries Used

- Pandas
- NumPy
- Matplotlib
- Scikit-learn

---

## Methodology

1. Load the dataset using Pandas.
2. Display the first five records.
3. Identify numerical and categorical features.
4. Check for missing values.
5. Handle missing values in the `TotalCharges` column.
6. Encode categorical variables using LabelEncoder.
7. Split the dataset into 80% training and 20% testing sets.
8. Train a Logistic Regression model.
9. Predict customer churn on the test dataset.
10. Evaluate the model using:
   - Accuracy Score
   - Precision
   - Recall
   - F1-Score
   - Confusion Matrix

---

## Results

The Logistic Regression model successfully predicted customer churn with good performance. The model correctly classified most customers and achieved satisfactory Accuracy, Precision, Recall, and F1-Score. The confusion matrix showed that the model was able to identify both churn and non-churn customers effectively, although a few customers were misclassified.

---

## Observations

- Logistic Regression performed well for binary classification.
- Proper preprocessing and encoding improved model performance.
- The confusion matrix indicated that most customer records were classified correctly.

---

## Conclusion

Customer churn prediction is an important application of machine learning in the telecommunications industry. In this project, the Telco Customer Churn dataset was preprocessed by handling missing values and encoding categorical variables before training a Logistic Regression model. The model achieved good performance based on Accuracy, Precision, Recall, and F1-Score, demonstrating its effectiveness for binary classification. Features such as contract type, tenure, monthly charges, and payment method influence customer churn. One limitation of Logistic Regression is that it assumes a linear relationship between the features and the target variable, making it less effective for capturing complex nonlinear patterns. More advanced algorithms such as Random Forest or Gradient Boosting can provide improved performance.

---

## Project Structure

```
Assignment-2/
│── Assignment-2.py
│── README.md
│── requirements.txt
│── WA_Fn-UseC_-Telco-Customer-Churn.csv
```

---

## How to Run

1. Download the dataset from Kaggle.
2. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project folder.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the project:

```bash
python Assignment-2.py
```

---

## Author

**Name:** Aditya Raj

**Course:** B.Tech CSE (Cyber Security and Digital Forensics)

**University:** VIT Bhopal University


# EXAMGUARD (Developed By Himanshu Tiwari)

## Machine Learning-Based Examination Paper Leakage Risk Prediction System

EXAMGUARD is a machine learning-based application designed to predict examination security risks. It analyzes examination-related information provided by users and classifies the estimated risk as Low, Medium, or High.

The main objective of this project is to help examination authorities identify possible security weaknesses and take preventive measures before an examination.

## Features

- Predicts examination security risk levels.
- Supports Computer-Based Tests (CBT) and offline examinations.
- Classifies risk into Low, Medium, and High categories.
- Displays model-estimated risk scores.
- Identifies possible security weaknesses.
- Suggests preventive security actions.
- Predicts required security actions.
- Generates downloadable PDF assessment reports.
- Provides a simple and interactive user interface.

## Machine Learning Algorithms

The project implements and compares four machine learning algorithms:

- Decision Tree
- Random Forest
- Logistic Regression
- XGBoost

These algorithms are evaluated to identify their performance in examination risk classification.

## Dataset

The project uses a custom-created dataset containing different examination-related security features. The dataset was prepared using information gathered from research papers and reported examination paper leakage cases. 
The dataset is used for training and evaluating machine learning models. It represents simulated examination security conditions.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- Matplotlib
- Seaborn

## Installation and Setup

 Step 1: Clone the repository

git clone https://github.com/tiwariharsh7244-sketch/ExamGaurd.git
cd ExamGaurd

 Step 2: Create a virtual environment
 
python -m venv .venv

#Step 3: Activate the virtual environment

For Windows PowerShell:

.venv\Scripts\Activate.ps1

Step 4: Install dependencies

pip install -r requirements.txt

Step 5: Run the application

streamlit run app/streamlit_app.py


## Working of the System

1. The user enters examination-related details.
2. The system processes the input information.
3. The trained machine learning model analyzes the input.
4. The system predicts the examination risk category.
5. Estimated scores, security observations, and recommendations are displayed.
6. The user can download the assessment report in PDF format.

## Applications

The system can be used for risk assessment in:

- School Board Examinations
- University Examinations
- Entrance Examinations
- Government Recruitment Examinations
- Private-Sector Recruitment Examinations

## Limitations

- The prediction depends on the quality of the dataset.
- Incorrect user inputs may affect the results.
- The system does not directly detect actual paper leakage.
- It does not provide real-time examination monitoring.
- Estimated model scores do not represent actual paper leakage probabilities.
- The system cannot guarantee complete examination security.

## Future Scope

- Integration of larger real-world datasets.
- Real-time examination security monitoring.
- Improved machine learning model performance.
- Advanced data analysis and visualization.
- Integration with existing examination management systems.
- Automated security alerts and notifications.

## Project Purpose

This project is developed for academic and educational purposes. It demonstrates the practical use of machine learning in examination security risk assessment.

## Academic Information

**Course:** M.Tech in Computer Science and Engineering  
**Institution:** Central University of Rajasthan (CURAJ)

## Disclaimer

EXAMGUARD is a decision-support system. Its predictions are based on the information provided by users and the patterns learned by machine learning models. It should not be considered a guaranteed method of detecting or preventing examination paper leakage.

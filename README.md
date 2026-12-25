# 🩺 Diabetes Insight
### Early-Stage Diabetes Risk Prediction Using Machine Learning

Diabetes Insight is a machine learning project designed to predict whether an individual may show signs associated with early-stage diabetes based on a set of demographic and symptom-related inputs.

The project uses supervised machine learning algorithms to analyze patterns in a dataset and classify input cases as either **Positive** or **Negative**. It also includes an interactive web application built with Streamlit, allowing users to enter information and receive model predictions.

> **Disclaimer:** This project is developed for educational and demonstration purposes only. It is not a medical diagnostic tool and must not be used as a substitute for professional medical advice, testing, or diagnosis.

---

## 📌 Project Overview

The main objective of this project is to demonstrate how machine learning can be applied to a healthcare-related classification problem.

The project follows a complete machine learning workflow:

1. Dataset collection and exploration.
2. Data preprocessing and preparation.
3. Training multiple classification algorithms.
4. Evaluating and comparing model performance.
5. Selecting a suitable model.
6. Building an interactive prediction interface.
7. Deploying the application for online access.

## 📊 Dataset

This project uses the **Early Stage Diabetes Risk Prediction Dataset** from the UCI Machine Learning Repository.

- **Total records:** 520
- **Input features:** 16
- **Target variable:** `class`
- **Problem type:** Binary classification

### Input Features

The dataset contains demographic information and symptoms associated with early-stage diabetes:

| Feature | Description |
|---|---|
| Age | Age of the individual |
| Gender | Gender |
| Polyuria | Frequent urination |
| Polydipsia | Excessive thirst |
| Sudden weight loss | Sudden weight loss |
| Weakness | General weakness |
| Polyphagia | Excessive hunger |
| Genital thrush | Presence of genital thrush |
| Visual blurring | Blurred vision |
| Itching | Presence of itching |
| Irritability | Irritability |
| Delayed healing | Slow wound healing |
| Partial paresis | Partial muscle weakness |
| Muscle stiffness | Muscle stiffness |
| Alopecia | Hair loss |
| Obesity | Obesity indicator |

The target variable contains two possible classes:

- **Positive:** The record is classified as positive by the model.
- **Negative:** The record is classified as negative by the model.

Dataset source: [UCI Machine Learning Repository – Early Stage Diabetes Risk Prediction](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction)

---

## 🤖 Machine Learning Models

Four classification algorithms were trained and evaluated:

1. **Logistic Regression** – A statistical classification algorithm used to estimate the probability of a binary outcome.
2. **Decision Tree** – A tree-based algorithm that makes predictions through a sequence of decision rules.
3. **Random Forest** – An ensemble learning algorithm that combines multiple decision trees to improve predictive performance.
4. **Support Vector Machine (SVM)** – An algorithm that identifies a decision boundary separating different classes.

### Data Preprocessing

Before training, the dataset was prepared using a preprocessing pipeline:

- **StandardScaler:** Used to standardize the numerical `Age` feature.
- **OneHotEncoder:** Used to convert categorical input features into numerical representations.
- **ColumnTransformer:** Applied the appropriate preprocessing method to each feature type.
- **Pipeline:** Combined preprocessing and model training into a single workflow.

The dataset was divided into training and testing sets using an 80/20 split with stratification to preserve class proportions.

- Training set: 416 records
- Testing set: 104 records

### Model Evaluation

The models were evaluated using 5-fold stratified cross-validation.

The following metrics were considered:

- **Accuracy:** The proportion of all predictions that were correct.
- **Precision:** The proportion of positive predictions that were actually positive.
- **Recall:** The proportion of actual positive cases correctly identified.
- **F1-Score:** The harmonic mean of precision and recall.

### Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Random Forest | 96.87% | 97.29% | 97.65% | 97.46% |
| SVM | 96.15% | 96.91% | 96.86% | 96.87% |
| Decision Tree | 96.15% | 97.29% | 96.49% | 96.86% |
| Logistic Regression | 93.26% | 94.92% | 94.12% | 94.48% |

### Final Model Selection

Based on the cross-validation results, **Random Forest** was selected as the final model because it achieved the highest accuracy, recall, and F1-score among the evaluated algorithms.

The final trained model, including its preprocessing pipeline, was saved using Joblib for use in the Streamlit application.

---

## 🖥️ Web Application

The project includes an interactive web interface developed using Streamlit.

### Main Features

- Interactive input form for demographic and symptom-related information.
- Machine learning-based classification.
- Positive and Negative prediction outcomes.
- Model-estimated probability percentages for the predicted classes.
- User-friendly interface for interacting with the trained model.

### Application Preview
<img width="928" height="385" alt="Screenshot 2026-12-25 230722" src="https://github.com/user-attachments/assets/a792ef96-d6a7-4351-9d26-a7d08c73e190" />
<img width="846" height="406" alt="Screenshot 2026-12-25 230754" src="https://github.com/user-attachments/assets/9284ba65-df54-4a29-9c58-dded10795b10" />
<img width="899" height="377" alt="Screenshot 2026-12-25 230856" src="https://github.com/user-attachments/assets/cd116657-87f8-4acd-b99b-3f70432fad46" />
<img width="889" height="326" alt="Screenshot 2026-12-25 230933" src="https://github.com/user-attachments/assets/1fb9fe41-1119-4a0b-a2a9-8bee87bee953" />

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Saving and loading the trained model |
| Streamlit | Interactive web application |
| Matplotlib / Seaborn | Data visualization (if used in the training notebook) |
| Google Colab | Model development and experimentation |
| GitHub | Source code hosting |
| Streamlit Community Cloud | Application deployment |

---

## 📁 Project Structure

```text
diabetes-prediction/
│
├── app.py
│   └── Streamlit web application
│
├── diabetes_prediction_model.joblib
│   └── Trained Random Forest pipeline
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
└── screenshots/
    └── Application screenshots (optional)
```

---

## ⚙️ Installation and Setup

Follow these steps to run the application locally.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/diabetes-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd diabetes-prediction
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser. If it does not, Streamlit will provide a local URL in the terminal.

---

## 🌐 Deployment

The application can be deployed using **Streamlit Community Cloud**.

General deployment steps:

1. Upload the project files to a GitHub repository.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub account.
4. Select the project repository.
5. Set `app.py` as the main application file.
6. Deploy the application.

Once deployment is complete, Streamlit provides a public URL through which the application can be accessed.

---

## ⚠️ Limitations

- The model was trained on a relatively small dataset of 520 records.
- Predictions depend on patterns learned from the available dataset.
- The dataset may not represent all populations or real-world medical conditions.
- Model-estimated probabilities should not be interpreted as medically validated individual risk percentages.
- A positive or negative prediction does not confirm or rule out diabetes.

The application is intended for machine learning education and demonstration, not clinical use.

---

## 🎯 Project Objectives

Through this project, the aim is to demonstrate:

- How real-world datasets can be prepared for machine learning.
- How different classification algorithms can be trained and compared.
- How evaluation metrics help in selecting a model.
- How a trained machine learning pipeline can be integrated into a web application.
- How Python and Streamlit can be used to build an interactive machine learning system.

---

## 👨‍💻 Author

**[Your Name]**

High School Student | Machine Learning Enthusiast

---

## 📜 License

This project is available for educational and learning purposes. If you intend to reuse or redistribute the dataset, model, or code, check the relevant licenses and attribution requirements.

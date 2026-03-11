# 🏥 Hospital Cost Analysis Dashboard

![Python](https://img.shields.io/badge/python-3.10-blue)
![Pandas](https://img.shields.io/badge/pandas-data%20analysis-orange)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-machine%20learning-yellow)
![Streamlit](https://img.shields.io/badge/streamlit-dashboard-red)

Interactive dashboard for **hospital cost analysis and medical supply consumption**.

This project applies **data analysis and machine learning techniques** to identify consumption patterns, detect anomalies, and support **inventory purchasing decisions** in a hospital environment.

---

# 📊 Dashboard Preview

![Dashboard Preview](dashboard_preview.png)

---

# 🚀 Features

- 📊 Hospital cost indicators
- 🔍 Material consumption analysis
- 🏥 Sector-level analysis
- 🛒 Purchase cost simulator
- 🚨 Anomaly detection in consumption
- 📈 Consumption estimation by sector
- 🤖 Intelligent purchase recommendation

---

# 🧠 Project Architecture

```
Raw Hospital Data
        ↓
Data Processing
        ↓
Exploratory Data Analysis (EDA)
        ↓
Machine Learning Models
        ↓
Streamlit Dashboard
```

---

# 🛠 Technologies Used

- Python
- pandas
- scikit-learn
- Streamlit
- Jupyter Notebook

---

# 📂 Project Structure

```
hospital-cost-analysis
│
├── dashboard/
│   └── app.py                # Streamlit dashboard
│
├── data/
│   └── README.md             # Dataset not included
│
├── models/
│
├── notebooks/
│   ├── 01_data_processing.ipynb
│   ├── 02_EDA.ipynb
│   └── 03_machine_learning.ipynb
│
├── src/
│   ├── abc_analysis.py
│   ├── anomaly_detection.py
│   └── cost_prediction.py
│
├── train_model.py
├── requirements.txt
└── README.md
```

---

# ▶️ How to Run the Project

Clone the repository:

```bash
git clone https://github.com/lugabrield/hospital-cost-analysis.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

---

# 🔒 Dataset

The original dataset is **not included in this repository due to confidentiality**.

This project contains only the **analysis pipeline, machine learning models, and dashboard implementation**.

---

# 📌 Future Improvements

- Time-series demand forecasting
- Advanced inventory optimization
- Automated supply alerts
- Integration with hospital ERP systems

---

# 👨‍💻 Author

Data Science project focused on **healthcare cost analysis and supply management**.

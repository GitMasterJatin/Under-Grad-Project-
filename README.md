# 🌊 Ganga River Water Quality Analysis & Virtual Sensor Framework  
### Spatio-Temporal Analytics • Machine Learning • IoT-Based Virtual Sensing • Streamlit Dashboard

---

## 🚀 Project Overview
This project analyzes multi-station water quality data from the **Ganga River** to understand its spatio-temporal dynamics and to develop a **Virtual Sensor Framework** capable of predicting high-cost laboratory parameters like **BOD** and **COD** using low-cost IoT sensor measurements.

The project includes:
- Temporal and seasonal analysis  
- Spatial mapping across monitoring stations  
- Correlation and feature-importance study  
- Machine Learning prediction models  
- An interactive Streamlit dashboard  
- A real-time virtual (soft) sensor module  

---

## 🎯 Objectives
- Analyze **temporal variations** in water quality  
- Study **spatio-temporal differences** across stations  
- Evaluate **correlations** between water quality parameters  
- Apply **Machine Learning** techniques to predict key indicators  
- Build a **Virtual Sensor Framework** using low-cost IoT parameters  
- Deploy an interactive **dashboard for visualization and prediction**  

---

## 🗂️ Dataset Description
The dataset includes multi-station water quality measurements with the following columns:


### 💧 Low-Cost IoT Measurable Parameters
- pH  
- DO  
- Conductivity  
- Turbidity  
- Water Temperature  
- Water Level  

### 🧪 High-Cost Laboratory Parameters
- BOD  
- COD  
- TOC  
- Nitrate  
- Chloride  

These high-cost parameters are the **prediction targets** for the virtual sensor.

---

## 🧼 Data Preprocessing
- Normalized column names  
- Handled missing values & duplicates  
- Removed unrealistic outliers  
- Converted all numeric fields appropriately  
- Extracted temporal features (year, month, season, day-of-year)  
- Merged station metadata (latitude & longitude)  

---

## 📊 Analysis Performed

### 📈 Temporal Analysis
- Monthly and seasonal trends  
- Long-term patterns and monsoon effects  
- Variation of key parameters (BOD, DO, Turbidity, etc.)  

### 🗺️ Spatial Analysis
- GIS-style parameter mapping  
- Station-wise distribution plots  
- Hotspot identification  

### 🔗 Correlation & Feature Importance
- Pearson correlation  
- Mutual information  
- ML feature importance rankings  
- Identification of most influential low-cost parameters  

---

## 🤖 Machine Learning Models

### Models Implemented:
- **Random Forest Regressor**  
- **Gradient Boosting Regressor**  
- **Ensemble Models**

### Prediction Targets:
- **BOD** (Biochemical Oxygen Demand)  
- **COD** (Chemical Oxygen Demand)

### Input Features:
Low-cost parameters such as:
- pH, DO, temperature, turbidity, conductivity, water level

### Evaluation Metrics:
- **R² Score**  
- **RMSE (Root Mean Squared Error)**  
- **MAE (Mean Absolute Error)**  

### Key Findings:
- Random Forest performed best with **high accuracy** and **low error**  
- Strong correlations like **BOD–COD**, **EC–Chloride**, **DO–BOD**  

---

## 🛰️ Virtual Sensor Framework
A **soft sensor** was developed to estimate high-cost parameters (BOD/COD) using low-cost IoT inputs.

### Features:
- Predicts BOD/COD in real-time  
- Eliminates 5-day BOD test delay  
- Reduces manual lab analysis cost  
- Enables continuous monitoring  
- Supports decision-making for river pollution control  

---

## 🖥️ Streamlit Dashboard
A multi-page dashboard was created with:
- Home overview  
- Spatio-temporal maps  
- Time-series trends  
- Correlation heatmaps  
- ML model predictions  
- Virtual sensor output  
- Dataset summary  

Command to run:
```bash
streamlit run app.py


├── app.py                     # Streamlit dashboard
├── models/                    # Saved ML models (pkl)
├── station_data_raw_split/    # Input station-wise CSVs
├── cpcb_station_location.csv  # Station metadata
├── README.md



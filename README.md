# 🛒 Shopper Spectrum

## Customer Segmentation and Product Recommendation System

Shopper Spectrum is a data-driven retail analytics project that combines Customer Segmentation and Product Recommendation techniques to help businesses understand customer behavior, improve retention, and increase sales through personalized recommendations.

The project uses the Online Retail Dataset and applies RFM Analysis, Clustering Algorithms, and Collaborative Filtering to generate actionable business insights.

---

## 📌 Project Objectives

* Analyze customer purchasing behavior.
* Segment customers into meaningful groups.
* Identify high-value and at-risk customers.
* Generate personalized product recommendations.
* Visualize business insights through an interactive dashboard.

---

## 🚀 Features

### Customer Segmentation

* RFM Analysis (Recency, Frequency, Monetary)
* K-Means Clustering
* Agglomerative Clustering
* DBSCAN Clustering
* Customer Segment Prediction

### Product Recommendation

* Item-Based Collaborative Filtering
* Cosine Similarity
* Top-N Product Recommendations

### Interactive Dashboard

* Sales Analysis
* Product Analysis
* Customer Analysis
* RFM Analysis
* Customer Segmentation Visualization

---

## 📊 Exploratory Data Analysis

The project includes comprehensive visualizations such as:

* Revenue by Country
* Monthly Revenue Trends
* Revenue Share by Country
* Top Selling Products
* Purchase Quantity Categories
* Product Price Categories
* Top Customers by Revenue
* Revenue Distribution
* RFM Distributions
* Customer Segment Distribution
* 2D and 3D Cluster Visualizations

---

## 🛠️ Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Seaborn
* Plotly
* Scikit-learn
* Streamlit
* Pickle

---

## 🤖 Machine Learning Techniques

### Customer Segmentation

* K-Means Clustering
* Agglomerative Clustering
* DBSCAN

### Recommendation System

* Item-Based Collaborative Filtering
* Cosine Similarity

### Model Evaluation

* Elbow Method
* Silhouette Score

---

## 📁 Project Structure

```text
Shopper_Spectrum/
│
├── app.py
├── online_retail.csv
├── rfm_clusters.csv
│
├── notebook.ipynb
│
├── models/
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   ├── cluster_labels.pkl
│   ├── recommendations.pkl
│   └── product_names.pkl
│
└── README.md
```

---

## 👥 Customer Segments

The model categorizes customers into:

* High Value Customers
* Loyal Customers
* Regular Customers
* At-Risk Customers

---

## 📈 Business Impact

* Customer Retention
* Personalized Marketing
* Product Cross-Selling
* Inventory Optimization
* Revenue Growth
* Customer Lifetime Value Analysis

---

## ▶️ Run the Application

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Launch Streamlit

```bash
streamlit run app.py
```

---

## 📷 Dashboard Modules

* 🏠 Home
* 📊 EDA Dashboard
* 👥 Customer Segmentation
* 🎁 Product Recommendation
* ℹ️ About Project

---

## 🎯 Conclusion

Shopper Spectrum demonstrates how machine learning can transform raw retail transaction data into meaningful business intelligence. By combining customer segmentation with personalized product recommendations, businesses can improve customer engagement, increase sales, and make data-driven decisions.

---

Developed using Python, Machine Learning, and Streamlit.

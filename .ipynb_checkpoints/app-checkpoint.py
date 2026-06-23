import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.block-container{
    padding-top:2rem;
}

.metric-card{
    background:#f8f9fa;
    padding:15px;
    border-radius:10px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv("online_retail.csv")

    rfm = pd.read_csv(
        "rfm_clusters.csv"
    )

    return df, rfm

df, rfm = load_data()

# =====================================================
# LOAD MODELS
# =====================================================

@st.cache_resource
def load_models():

    with open(
        "models/kmeans_model.pkl",
        "rb"
    ) as f:

        kmeans = pickle.load(f)

    with open(
        "models/scaler.pkl",
        "rb"
    ) as f:

        scaler = pickle.load(f)

    with open(
        "models/cluster_labels.pkl",
        "rb"
    ) as f:

        cluster_labels = pickle.load(f)

    with open(
        "models/recommendations.pkl",
        "rb"
    ) as f:

        recommendations = pickle.load(f)

    with open(
        "models/product_names.pkl",
        "rb"
    ) as f:

        product_names = pickle.load(f)

    return (
        kmeans,
        scaler,
        cluster_labels,
        recommendations,
        product_names
    )

(
    kmeans,
    scaler,
    cluster_labels,
    recommendation_dict,
    product_names
) = load_models()

# =====================================================
# RECOMMENDATION FUNCTION
# =====================================================

def recommend_product(product):

    return recommendation_dict.get(
        product,
        []
    )

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title(
    "🛒 Shopper Spectrum"
)

page = st.sidebar.radio(

    "Navigation",

    [
        "🏠 Home",
        "📊 EDA Dashboard",
        "👥 Customer Segmentation",
        "🎁 Product Recommendation",
        "ℹ️ About"
    ]
)

# =====================================================
# HOME
# =====================================================

if page == "🏠 Home":

    st.title(
        "🛒 Shopper Spectrum"
    )

    st.markdown(
        """
        Customer Segmentation and Product Recommendation System
        """
    )

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        st.metric(
            "Transactions",
            len(df)
        )

    with c2:
        st.metric(
            "Customers",
            df["CustomerID"].nunique()
        )

    with c3:
        st.metric(
            "Products",
            df["Description"].nunique()
        )

    with c4:
        st.metric(
            "Countries",
            df["Country"].nunique()
        )

    st.markdown("---")

    st.subheader(
        "Business Use Cases"
    )

    st.write(
        """
        • Customer Segmentation

        • Personalized Recommendations

        • Customer Retention

        • Inventory Optimization

        • Revenue Analysis
        """
    )

# =====================================================
# EDA
# =====================================================

elif page == "📊 EDA Dashboard":

    st.title("📊 Exploratory Data Analysis")

    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    rfm = pd.read_csv("rfm_clusters.csv")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🌍 Sales Analysis",
        "📦 Product Analysis",
        "👥 Customer Analysis",
        "🎯 RFM Analysis",
        "📈 Segmentation"
    ])

    # =====================================================
    # SALES ANALYSIS
    # =====================================================

    with tab1:

        st.subheader("Top 10 Countries by Revenue")

        country_sales = (
            df.groupby("Country")["Revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        fig1 = px.bar(
            x=country_sales.index,
            y=country_sales.values,
            title="Revenue by Country"
        )
        
        fig1.update_layout(
            xaxis_title="Country",
            yaxis_title="Revenue (£)"
        )
        st.plotly_chart(fig1, use_container_width=True)

        st.subheader("Monthly Revenue Trend")

        monthly_sales = (
            df.groupby(
                df["InvoiceDate"].dt.to_period("M")
            )["Revenue"]
            .sum()
            .reset_index()
        )

        monthly_sales["InvoiceDate"] = (
            monthly_sales["InvoiceDate"]
            .astype(str)
        )

        fig2 = px.line(
            monthly_sales,
            x="InvoiceDate",
            y="Revenue",
            markers=True,
            title="Monthly Revenue Trend"
        )
        
        fig2.update_layout(
            xaxis_title="Month",
            yaxis_title="Revenue (£)"
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Revenue Share by Country")

        country_pie = (
            df.groupby("Country")["Revenue"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
            .reset_index()
        )

        fig3 = px.pie(
            country_pie,
            names="Country",
            values="Revenue",
            title="Revenue Share by Top Countries"
        )
        
        fig3.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(fig3, use_container_width=True)

    # =====================================================
    # PRODUCT ANALYSIS
    # =====================================================

    with tab2:

        st.subheader("Top Selling Products")

        top_products = (
            df.groupby("Description")["Quantity"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        fig4 = px.bar(
            x=top_products.index,
            y=top_products.values,
            title="Top Selling Products"
        )
        
        fig4.update_layout(
            xaxis_title="Product",
            yaxis_title="Units Sold"
        )

        st.plotly_chart(fig4, use_container_width=True)

        st.subheader("🛒 Quantity Purchase Categories")
        bins = [0, 1, 5, 10, 20, 50, 100, 1000]
        
        labels = ["1","2-5","6-10","11-20","21-50","51-100","100+"]
        quantity_bucket = pd.cut(df["Quantity"],bins=bins,labels=labels)
        bucket_counts = (quantity_bucket.value_counts().sort_index())
        fig5 = px.bar(x=bucket_counts.index.astype(str),y=bucket_counts.values,title="Purchase Quantity Categories")
        fig5.update_layout(xaxis_title="Quantity Range",yaxis_title="Number of Transactions")
        st.plotly_chart(fig5, use_container_width=True)

        st.subheader("🏷️ Product Price Categories")
        bins = [0, 1, 5, 10, 20, 50, 100, 1000]
        labels = ["£0-1","£1-5","£5-10","£10-20","£20-50","£50-100","£100+"]
        price_bucket = pd.cut(df["UnitPrice"],bins=bins,labels=labels)
        price_counts = (price_bucket.value_counts().sort_index())
        fig6 = px.bar(x=price_counts.index.astype(str),y=price_counts.values,title="Product Price Categories")
        fig6.update_layout(xaxis_title="Price Range (£)",yaxis_title="Number of Products")
        st.plotly_chart(fig6,use_container_width=True)

        # =====================================================
        # CUSTOMER ANALYSIS
        # =====================================================
        
        with tab3:
        
            # ---------------------------------
            # Top Customers
            # ---------------------------------
        
            st.subheader("👑 Top 10 Customers by Revenue")
            top_customers = (
                df.groupby("CustomerID")["Revenue"]
                .sum()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            
            top_customers["CustomerID"] = (
                top_customers["CustomerID"]
                .astype(str)
            )
            
            fig = px.bar(
                top_customers,
                x="CustomerID",
                y="Revenue",
                title="Top 10 Customers by Revenue"
            )
            fig.update_layout(
                xaxis_title="Customer ID",
                yaxis_title="Revenue (£)"
            )
            st.plotly_chart(
                fig,
                use_container_width=True
            )
        
            # ---------------------------------
            # Revenue Contribution
            # ---------------------------------
        
            st.subheader("🏆 Revenue Contribution of Top Customers")
        
            top10_revenue = top_customers["Revenue"].sum()
            total_revenue = df["Revenue"].sum()
        
            contribution = round(
                (top10_revenue / total_revenue) * 100,
                2
            )
        
            col1, col2 = st.columns(2)
        
            with col1:
                st.metric(
                    "Top 10 Customers Revenue",
                    f"£{top10_revenue:,.0f}"
                )
        
            with col2:
                st.metric(
                    "Contribution to Total Revenue",
                    f"{contribution}%"
                )
        
            # ---------------------------------
            # Revenue Distribution
            # ---------------------------------
        
            st.subheader("💰 Revenue Distribution")
        
            revenue_limit = (
                df["Revenue"]
                .quantile(0.99)
            )
        
            revenue_plot = df[
                (df["Revenue"] > 0) &
                (df["Revenue"] <= revenue_limit)
            ]
        
            fig8 = px.histogram(
                revenue_plot,
                x="Revenue",
                nbins=40,
                title="Revenue Distribution (99% of Transactions)"
            )
        
            fig8.update_layout(
                xaxis_title="Revenue (£)",
                yaxis_title="Number of Transactions"
            )
        
            st.plotly_chart(
                fig8,
                use_container_width=True
            )
    # =====================================================
    # RFM ANALYSIS
    # =====================================================

    with tab4:

        col1, col2, col3 = st.columns(3)

        with col1:

            fig10 = px.histogram(
                rfm,
                x="Recency",
                title="Recency"
            )

            st.plotly_chart(
                fig10,
                use_container_width=True
            )

        with col2:

            fig11 = px.histogram(
                rfm,
                x="Frequency",
                title="Frequency"
            )

            st.plotly_chart(
                fig11,
                use_container_width=True
            )

        with col3:

            fig12 = px.histogram(
                rfm,
                x="Monetary",
                title="Monetary"
            )

            st.plotly_chart(
                fig12,
                use_container_width=True
            )

    # =====================================================
    # SEGMENTATION ANALYSIS
    # =====================================================

    with tab5:

        st.subheader(
            "Customer Segment Distribution"
        )

        cluster_counts = (
            rfm["Segment"]
            .value_counts()
            .reset_index()
        )

        cluster_counts.columns = [
            "Segment",
            "Count"
        ]

        fig13 = px.bar(
            cluster_counts,
            x="Segment",
            y="Count",
            color="Segment"
        )

        st.plotly_chart(
            fig13,
            use_container_width=True
        )

        st.subheader(
            "RFM Customer Segments"
        )

        fig14 = px.scatter(
            rfm,
            x="Frequency",
            y="Monetary",
            color="Segment",
            size="Monetary",
            hover_data=["Recency"]
        )

        st.plotly_chart(
            fig14,
            use_container_width=True
        )

        st.subheader(
            "3D Customer Segmentation"
        )

        fig15 = px.scatter_3d(
            rfm,
            x="Recency",
            y="Frequency",
            z="Monetary",
            color="Segment"
        )

        st.plotly_chart(
            fig15,
            use_container_width=True
        )
# =====================================================
# CUSTOMER SEGMENTATION
# =====================================================

elif page == "👥 Customer Segmentation":

    st.title(
        "👥 Customer Segmentation"
    )

    recency = st.number_input(
        "Recency",
        min_value=0,
        value=30
    )

    frequency = st.number_input(
        "Frequency",
        min_value=1,
        value=5
    )

    monetary = st.number_input(
        "Monetary",
        min_value=0.0,
        value=1000.0
    )

    if st.button(
        "Predict Segment"
    ):

        sample = pd.DataFrame(
            [[
                recency,
                frequency,
                monetary
            ]],
            columns=[
                "Recency",
                "Frequency",
                "Monetary"
            ]
        )

        scaled = scaler.transform(
            sample
        )

        cluster = kmeans.predict(
            scaled
        )[0]

        segment = cluster_labels[
            cluster
        ]

        st.success(
            f"Segment : {segment}"
        )

# =====================================================
# PRODUCT RECOMMENDATION
# =====================================================

elif page == "🎁 Product Recommendation":

    st.title(
        "🎁 Product Recommendation"
    )

    product = st.selectbox(
        "Select Product",
        sorted(product_names)
    )

    if st.button(
        "Get Recommendations"
    ):

        recommendations = (
            recommend_product(
                product
            )
        )

        st.subheader(
            "Recommended Products"
        )

        for i,item in enumerate(
            recommendations,
            start=1
        ):

            st.write(
                f"{i}. {item}"
            )

# =====================================================
# ABOUT
# =====================================================

elif page == "ℹ️ About":

    st.title(
        "ℹ️ About Project"
    )

    st.markdown("""
    ### Algorithms Used

    - RFM Analysis

    - KMeans Clustering

    - Agglomerative Clustering

    - DBSCAN

    - Collaborative Filtering

    - Cosine Similarity

    ### Best Model

    KMeans was selected based on
    Silhouette Score and cluster
    interpretability.

    ### Recommendation System

    Item-Based Collaborative
    Filtering using Cosine Similarity.
    """)
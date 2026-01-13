

# EDA Functions
def generate_summary(df):
    """Generate a summary of the dataset."""
    summary = {
        "Data Types": df.dtypes,
        "Missing Values": df.isnull().sum(),
        "Basic Statistics": df.describe(include="all").T,
    }
    return summary

def handle_missing_values(df):
    """Handle missing values by imputing median for numeric columns."""
    numeric_columns = df.select_dtypes(include=["float64", "int64"]).columns
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
    return df

def plot_missing_data(df):
    """Visualize missing data."""
    msno.matrix(df)
    plt.title("Missing Data Matrix")
    st.pyplot()

def plot_correlation_matrix(df):
    """Plot a correlation matrix for numeric columns."""
    numeric_df = df.select_dtypes(include=["float64", "int64"])
    if not numeric_df.empty:
        plt.figure(figsize=(12, 8))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
        plt.title("Correlation Matrix")
        st.pyplot()

def plot_histograms(df):
    """Plot histograms for numeric columns."""
    numeric_columns = df.select_dtypes(include=["float64", "int64"]).columns
    if not numeric_columns.empty:
        df[numeric_columns].hist(bins=20, figsize=(10, 8))
        plt.suptitle("Distributions of Numerical Columns")
        st.pyplot()

def plot_boxplots(df):
    """Plot boxplots for numeric columns."""
    numeric_columns = df.select_dtypes(include=["float64", "int64"]).columns
    for col in numeric_columns:
        if df[col].dropna().shape[0] > 0: 
            plt.figure(figsize=(6, 4))
            sns.boxplot(x=df[col])
            plt.title(f"Box Plot for {col}")
            st.pyplot()

def plot_categorical_data(df):
    """Plot bar charts for categorical columns."""
    cat_columns = df.select_dtypes(include=["object"]).columns
    for col in cat_columns:
        plt.figure(figsize=(8, 6))
        df[col].value_counts().plot(kind="bar", color="skyblue")
        plt.title(f"Bar Plot for {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.xticks(rotation=45)
        st.pyplot()

# Function to combine uploaded files
def load_multiple_files(uploaded_files):
    """Load multiple files and concatenate them into one dataframe."""
    dataframes = []
    for uploaded_file in uploaded_files:
        try:
            if uploaded_file.name.endswith(".xlsx"):
                df = pd.read_excel(uploaded_file)
            elif uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                st.error(f"Unsupported file type: {uploaded_file.name}")
                continue
            dataframes.append(df)
        except Exception as e:
            st.error(f"Error loading file {uploaded_file.name}: {e}")
    return pd.concat(dataframes, ignore_index=True) if dataframes else None

# Generate EDA Report
def generate_report(df):
    """Perform EDA and return the summary report."""
    df = handle_missing_values(df)
    
    summary = generate_summary(df)
    report = (
        f"Data Types:\n{summary['Data Types']}\n\n"
        f"Missing Values:\n{summary['Missing Values']}\n\n"
        f"Basic Statistics:\n{summary['Basic Statistics']}\n"
    )
    
    # Save the report as text
    report_path = "EDA_Report.txt"
    with open(report_path, "w") as file:
        file.write(report)
    
    return report_path

# Streamlit UI
def main():
    st.title("Automated EDA Report Generator")
    st.write("Upload your datasets (CSV/Excel) and get a complete EDA report with visualizations.")

    # File uploader (multiple files)
    uploaded_files = st.file_uploader("Choose files", type=["csv", "xlsx"], accept_multiple_files=True)

    if uploaded_files:
        df = load_multiple_files(uploaded_files)
        if df is not None:
            st.write(f"Data loaded successfully. Shape: {df.shape}")
            
            # Show summary statistics
            st.subheader("Summary Statistics")
            st.write(generate_summary(df)["Basic Statistics"])

            # Visualizations
            st.subheader("Missing Data Visualization")
            plot_missing_data(df)

            st.subheader("Correlation Matrix")
            plot_correlation_matrix(df)

            st.subheader("Histograms")
            plot_histograms(df)

            st.subheader("Boxplots")
            plot_boxplots(df)

            st.subheader("Categorical Data Visualization")
            plot_categorical_data(df)

            # Generate and download the report
            st.subheader("Download EDA Report")
            report_path = generate_report(df)
            with open(report_path, "rb") as file:
                st.download_button(label="Download EDA Report", data=file, file_name=report_path)

if __name__ == "__main__":
    main()

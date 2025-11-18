CORD-19 Data Explorer

This project is an analysis of the CORD-19 research dataset. It includes a Python script for data cleaning and visualization, and a simple interactive web app built with Streamlit to display the findings.
🚀 Quick Start
1. Install Dependencies

pip install -r requirements.txt

2. Data Setup

    Important The metadata.csv data file is not included in this repository due to its large size. You must download it separately.

    Download the metadata.csv file from the Kaggle CORD-19 Challenge.

    Kaggle download location

    Place the downloaded metadata.csv file in the root of this project directory.

3. Run Data Analysis

This script will process the data and save several plots as PNG files.

python3 cord19_analysis.py

4. Launch Interactive Web App

streamlit run streamlit_app.py

📊 Findings & Visualizations

The analysis script generates the following visualizations, which are also displayed in the Streamlit app:

    Publications by Year: A bar chart showing the volume of research over time.
    Top Journals: A horizontal bar chart of the most frequent publishers.
    Word Count Distributions: Histograms showing the length of abstracts and titles.
    Source Distribution: A pie chart showing the breakdown of publication sources.

The analysis shows a significant increase in publications in 2020 and 2021, with PLoS One being one of the most active journals.
🛠️ Tools Used

    Python 3.7+
    pandas
    matplotlib
    seaborn
    streamlit
    wordcloud
    numpy
    plotly

#!/usr/bin/env python3

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

class CORD19StreamlitApp:
    """Streamlit application for CORD-19 data exploration"""
    
    def __init__(self):
        self.df = None
        self.df_clean = None
        

    
    def load_data(self):
        """Load or create data"""
        if 'df_clean' not in st.session_state:
            with st.spinner('Loading a 50,000-row sample of CORD-19 dataset...'):
                # To manage the large dataset, we load only a sample of the rows.
                N_ROWS_TO_SAMPLE = 50000

                # Prefer a small sample file if the user copied one into the app folder
                workspace_dir = Path(__file__).parent
                sample_file = workspace_dir / 'metadata_sample.csv'
                default_file = workspace_dir / 'metadata.csv'
                csv_path = sample_file if sample_file.exists() else (default_file if default_file.exists() else None)

                if csv_path is None:
                    st.error("metadata_sample.csv or metadata.csv not found in the app directory. Please copy one of these files into the app folder (see instructions).")
                    st.stop()

                df = pd.read_csv(str(csv_path), low_memory=False, nrows=N_ROWS_TO_SAMPLE)
                
                # --- Data Cleaning and Preparation ---
                df.dropna(subset=['publish_time', 'abstract', 'title', 'journal'], inplace=True)
                df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
                df.dropna(subset=['publish_time'], inplace=True)
                df['publication_year'] = df['publish_time'].dt.year
                df = df[df['publication_year'].between(2019, 2023)]

                df['abstract_word_count'] = df['abstract'].str.split().str.len().fillna(0)
                df['title_word_count'] = df['title'].str.split().str.len().fillna(0)
                
                df['publication_year'] = df['publication_year'].astype('int32')
                df['abstract_word_count'] = df['abstract_word_count'].astype('int32')
                df['title_word_count'] = df['title_word_count'].astype('int32')
                
                st.session_state.df_clean = df
        return st.session_state.df_clean
    
    def render_header(self):
        """Render the main header"""
        st.markdown('<h1 class="main-header">🔬 CORD-19 Data Explorer</h1>', unsafe_allow_html=True)
        st.markdown("""
        <div style='text-align: center; margin-bottom: 2rem;'>
            <p style='font-size: 1.2rem; color: #666;'>
                Interactive exploration of COVID-19 research publications from the CORD-19 dataset
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    def render_sidebar(self, df):
        """Render the sidebar with filters and controls"""
        st.sidebar.header("🎛️ Filters & Controls")
        
        # Year range filter
        year_range = st.sidebar.slider(
            "Select Publication Year Range",
            min_value=int(df['publication_year'].min()),
            max_value=int(df['publication_year'].max()),
            value=(int(df['publication_year'].min()), int(df['publication_year'].max())),
            step=1
        )
        
        # Journal filter
        all_journals = ['All'] + sorted(df['journal'].unique().tolist())
        selected_journal = st.sidebar.selectbox(
            "Select Journal",
            all_journals
        )
        
        # Source filter
        all_sources = ['All'] + sorted(df['source_x'].unique().tolist())
        selected_source = st.sidebar.selectbox(
            "Select Source",
            all_sources
        )
        
        # Word count filter
        word_count_range = st.sidebar.slider(
            "Abstract Word Count Range",
            min_value=int(df['abstract_word_count'].min()),
            max_value=int(df['abstract_word_count'].max()),
            value=(int(df['abstract_word_count'].min()), int(df['abstract_word_count'].max())),
            step=10
        )
        
        return {
            'year_range': year_range,
            'selected_journal': selected_journal,
            'selected_source': selected_source,
            'word_count_range': word_count_range
        }
    
    def filter_data(self, df, filters):
        """Apply filters to the dataframe"""
        filtered_df = df.copy()
        
        # Year filter
        filtered_df = filtered_df[
            (filtered_df['publication_year'] >= filters['year_range'][0]) &
            (filtered_df['publication_year'] <= filters['year_range'][1])
        ]
        
        # Journal filter
        if filters['selected_journal'] != 'All':
            filtered_df = filtered_df[filtered_df['journal'] == filters['selected_journal']]
        
        # Source filter
        if filters['selected_source'] != 'All':
            filtered_df = filtered_df[filtered_df['source_x'] == filters['selected_source']]
        
        # Word count filter
        filtered_df = filtered_df[
            (filtered_df['abstract_word_count'] >= filters['word_count_range'][0]) &
            (filtered_df['abstract_word_count'] <= filters['word_count_range'][1])
        ]
        
        return filtered_df
    
    def render_metrics(self, df):
        """Render key metrics"""
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="📄 Total Papers",
                value=f"{len(df):,}",
                delta=f"{len(df) - len(st.session_state.df_clean):,}" if 'df_clean' in st.session_state else None
            )
        
        with col2:
            avg_words = df['abstract_word_count'].mean()
            st.metric(
                label="📝 Avg Abstract Length",
                value=f"{avg_words:.0f} words"
            )
        
        with col3:
            unique_journals = df['journal'].nunique()
            st.metric(
                label="📚 Unique Journals",
                value=f"{unique_journals}"
            )
        
        with col4:
            date_range = f"{df['publication_year'].min():.0f} - {df['publication_year'].max():.0f}"
            st.metric(
                label="📅 Publication Range",
                value=date_range
            )
    
    def render_publications_by_year(self, df):
        """Render publications by year chart"""
        st.subheader("📈 Publications by Year")
        
        year_counts = df['publication_year'].value_counts().sort_index()
        
        # Create Plotly bar chart
        fig = px.bar(
            x=year_counts.index,
            y=year_counts.values,
            title="Number of Publications by Year",
            labels={'x': 'Year', 'y': 'Number of Publications'},
            color=year_counts.values,
            color_continuous_scale='Blues'
        )
        
        fig.update_layout(
            showlegend=False,
            height=400,
            xaxis_title="Year",
            yaxis_title="Number of Publications"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_top_journals(self, df, top_n=10):
        """Render top journals chart"""
        st.subheader("📚 Top Publishing Journals")
        
        journal_counts = df['journal'].value_counts().head(top_n)
        
        # Create horizontal bar chart
        fig = px.bar(
            x=journal_counts.values,
            y=journal_counts.index,
            orientation='h',
            title=f"Top {top_n} Journals by Publication Count",
            labels={'x': 'Number of Publications', 'y': 'Journal'},
            color=journal_counts.values,
            color_continuous_scale='Viridis'
        )
        
        fig.update_layout(
            showlegend=False,
            height=400,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_word_cloud(self, df):
        """Render word cloud"""
        st.subheader("☁️ Most Frequent Words in Titles")
        
        # Combine all titles
        all_titles = ' '.join(df['title'].astype(str))
        
        try:
            # Create word cloud
            wordcloud = WordCloud(
                width=800, 
                height=400, 
                background_color='white',
                max_words=100,
                colormap='viridis'
            ).generate(all_titles)
            
            # Display word cloud
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            ax.set_title('Most Frequent Words in Paper Titles', fontsize=16, fontweight='bold', pad=20)
            
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Could not create word cloud: {e}")
    
    def render_distributions(self, df):
        """Render distribution charts"""
        st.subheader("📊 Data Distributions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Abstract Word Count Distribution**")
            fig = px.histogram(
                df, 
                x='abstract_word_count',
                nbins=30,
                title="Distribution of Abstract Word Count",
                labels={'abstract_word_count': 'Word Count', 'count': 'Frequency'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("**Title Word Count Distribution**")
            fig = px.histogram(
                df, 
                x='title_word_count',
                nbins=20,
                title="Distribution of Title Word Count",
                labels={'title_word_count': 'Word Count', 'count': 'Frequency'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    def render_source_pie_chart(self, df):
        """Render source distribution pie chart"""
        st.subheader("📰 Publications by Source")
        
        source_counts = df['source_x'].value_counts()
        
        fig = px.pie(
            values=source_counts.values,
            names=source_counts.index,
            title="Distribution of Publications by Source"
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    def render_data_sample(self, df, n_rows=10):
        """Render a sample of the data"""
        st.subheader("📋 Data Sample")
        
        # Select columns to display
        display_columns = ['title', 'journal', 'publication_year', 'abstract_word_count', 'source_x']
        available_columns = [col for col in display_columns if col in df.columns]
        
        sample_df = df[available_columns].head(n_rows)
        
        # Format the dataframe for better display
        if 'abstract_word_count' in sample_df.columns:
            sample_df = sample_df.rename(columns={'abstract_word_count': 'Abstract Words'})
        if 'publication_year' in sample_df.columns:
            sample_df = sample_df.rename(columns={'publication_year': 'Year'})
        if 'source_x' in sample_df.columns:
            sample_df = sample_df.rename(columns={'source_x': 'Source'})
        
        st.dataframe(
            sample_df,
            use_container_width=True,
            height=400
        )
        
        # Show data info
        with st.expander("📊 Dataset Information"):
            st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
            st.write(f"**Date Range:** {df['publication_year'].min():.0f} - {df['publication_year'].max():.0f}")
            st.write(f"**Unique Journals:** {df['journal'].nunique()}")
            st.write(f"**Unique Sources:** {df['source_x'].nunique()}")
    
    def render_insights(self, df):
        """Render key insights"""
        st.subheader("💡 Key Insights")
        
        # Calculate insights
        top_journal = df['journal'].value_counts().index[0]
        top_journal_count = df['journal'].value_counts().iloc[0]
        top_year = df['publication_year'].value_counts().index[0]
        top_year_count = df['publication_year'].value_counts().iloc[0]
        avg_abstract_length = df['abstract_word_count'].mean()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            **📈 Publication Trends:**
            - Most active year: **{top_year}** ({top_year_count} papers)
            - Most prolific journal: **{top_journal}** ({top_journal_count} papers)
            - Average abstract length: **{avg_abstract_length:.1f} words**
            """)
        
        with col2:
            # Top keywords
            all_titles = ' '.join(df['title'].astype(str))
            words = all_titles.lower().split()
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'paper', 'study', 'research'}
            filtered_words = [word.strip('.,!?;:()[]{}"\'') for word in words 
                             if len(word) > 3 and word not in stop_words and word.isalpha()]
            top_keywords = pd.Series(filtered_words).value_counts().head(5)
            
            keywords_text = ", ".join([f"**{word}** ({count})" for word, count in top_keywords.items()])
            st.markdown(f"""
            **🔍 Top Keywords:**
            {keywords_text}
            """)
    
    def render_external_images(self):
        """Display external images (if present) from the app folder: top_journals.png, source_distribution.png, word_count_distributions.png"""
        workspace_dir = Path(__file__).parent
        images = [
            ('top_journals.png', 'Top Journals'),
            ('source_distribution.png', 'Source Distribution'),
            ('word_count_distributions.png', 'Word Count Distributions')
        ]
        available = [(workspace_dir / name, caption) for name, caption in images if (workspace_dir / name).exists()]
        if available:
            st.subheader("📎 Supplementary Visualizations")
            cols = st.columns(len(available))
            for col, (img_path, caption) in zip(cols, available):
                col.image(str(img_path), caption=caption, use_column_width=True)

    def run(self):
        """Run the Streamlit application"""
        # Load data
        df = self.load_data()
        
        # Render header
        self.render_header()
        
        # Render sidebar and get filters
        filters = self.render_sidebar(df)
        
        # Apply filters
        filtered_df = self.filter_data(df, filters)
        
        # Show filtering results
        if len(filtered_df) != len(df):
            st.info(f"🔍 Showing {len(filtered_df):,} papers (filtered from {len(df):,} total)")
        
        # Render metrics
        self.render_metrics(filtered_df)
        
        # Create tabs for different visualizations
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Trends", "📚 Journals", "☁️ Keywords", "📊 Distributions", "📋 Data"])
        
        with tab1:
            self.render_publications_by_year(filtered_df)
            self.render_source_pie_chart(filtered_df)
        
        with tab2:
            self.render_top_journals(filtered_df)
        
        with tab3:
            self.render_word_cloud(filtered_df)
        
        with tab4:
            self.render_distributions(filtered_df)
        
        with tab5:
            self.render_data_sample(filtered_df)
        
        # Render insights
        self.render_insights(filtered_df)

        # Show external images if user copied them into the app folder
        self.render_external_images()

        # Footer
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center; color: #666; margin-top: 2rem;'>
            <p>🔬 CORD-19 Data Explorer | Built with Streamlit</p>
            <p>Data Science Assignment - COVID-19 Research Analysis</p>
        </div>
        """, unsafe_allow_html=True)

def main():
    """Main function to run the Streamlit app"""
    app = CORD19StreamlitApp()
    app.run()

if __name__ == "__main__":
    main()
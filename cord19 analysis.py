#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12



def create_publications_by_year_plot(df):
    """Create publications by year chart"""
    print("Making year chart...")
    
    year_counts = df['publication_year'].value_counts().sort_index()
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(year_counts.index, year_counts.values, color='steelblue', alpha=0.7)
    plt.title('Publications by Year', fontsize=14, fontweight='bold')
    plt.xlabel('Year')
    plt.ylabel('Number of Papers')
    plt.grid(True, alpha=0.3)
    
    # add numbers on bars
    for bar, value in zip(bars, year_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                str(value), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('publications_by_year.png', dpi=150, bbox_inches='tight')
    print("Saved: publications_by_year.png")
    plt.show()

def create_top_journals_plot(df):
    """Create top journals chart"""
    print("Making journals chart...")
    
    journal_counts = df['journal'].value_counts().head(8)
    
    plt.figure(figsize=(10, 6))
    bars = plt.barh(range(len(journal_counts)), journal_counts.values, 
                   color='lightcoral', alpha=0.8)
    plt.yticks(range(len(journal_counts)), journal_counts.index)
    plt.title('Top Journals', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Papers')
    plt.grid(True, alpha=0.3)
    
    # add labels
    for i, (bar, value) in enumerate(zip(bars, journal_counts.values)):
        plt.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                str(value), va='center', ha='left')
    
    plt.tight_layout()
    plt.savefig('top_journals.png', dpi=150, bbox_inches='tight')
    print("Saved: top_journals.png")
    plt.show()

def create_word_count_distributions(df):
    """Create word count distribution charts"""
    print("Making word count charts...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # abstract word count
    ax1.hist(df['abstract_word_count'], bins=20, color='lightgreen', alpha=0.7)
    ax1.set_title('Abstract Word Count', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Words')
    ax1.set_ylabel('Count')
    ax1.grid(True, alpha=0.3)
    
    # title word count  
    ax2.hist(df['title_word_count'], bins=15, color='gold', alpha=0.7)
    ax2.set_title('Title Word Count', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Words')
    ax2.set_ylabel('Count')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('word_count_distributions.png', dpi=150, bbox_inches='tight')
    print("Saved: word_count_distributions.png")
    plt.show()

def create_source_distribution(df):
    """Create source distribution pie chart"""
    print("Making source chart...")
    
    source_counts = df['source_x'].value_counts()
    
    plt.figure(figsize=(8, 6))
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc']
    plt.pie(source_counts.values, labels=source_counts.index, 
            autopct='%1.1f%%', startangle=90, 
            colors=colors[:len(source_counts)])
    plt.title('Publications by Source', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('source_distribution.png', dpi=150, bbox_inches='tight')
    print("Saved: source_distribution.png")
    plt.show()

def print_analysis_summary(df):
    """Print analysis summary"""
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    
    print(f"Total papers: {len(df)}")
    print(f"Years: {df['publication_year'].min():.0f} - {df['publication_year'].max():.0f}")
    print(f"Avg abstract length: {df['abstract_word_count'].mean():.1f} words")
    print(f"Avg title length: {df['title_word_count'].mean():.1f} words")
    
    # Top insights
    top_journal = df['journal'].value_counts().index[0]
    top_journal_count = df['journal'].value_counts().iloc[0]
    print(f"Most active journal: {top_journal} ({top_journal_count} papers)")
    
    # Year with most publications
    top_year = df['publication_year'].value_counts().index[0]
    top_year_count = df['publication_year'].value_counts().iloc[0]
    print(f"Most publications in: {top_year} ({top_year_count} papers)")
    
    print(f"\nJournals: {df['journal'].nunique()}")
    print(f"Sources: {df['source_x'].nunique()}")
    
    print("\nCharts created:")
    print("- publications_by_year.png")
    print("- top_journals.png") 
    print("- word_count_distributions.png")
    print("- source_distribution.png")

def main():
    """Main analysis function"""
    print("CORD-19 Analysis")
    print("="*30)
    
    # Load and prepare a sample of the real dataset to manage memory usage
    N_ROWS_TO_SAMPLE = 50000
    print(f"Loading a sample of {N_ROWS_TO_SAMPLE} rows from metadata.csv...")
    df = pd.read_csv('metadata.csv', low_memory=False, nrows=N_ROWS_TO_SAMPLE)
    print(f"Loaded {len(df)} records.")

    # --- Data Cleaning and Preparation ---
    print("Cleaning and preparing data...")
    # Handle missing essential data
    df.dropna(subset=['publish_time', 'abstract', 'title', 'journal'], inplace=True)

    # Convert date and extract year
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df.dropna(subset=['publish_time'], inplace=True) # Drop rows where date conversion failed
    df['publication_year'] = df['publish_time'].dt.year
    df = df[df['publication_year'].between(2019, 2023)] # Filter for relevant years

    # Create word count features
    df['abstract_word_count'] = df['abstract'].str.split().str.len()
    df['title_word_count'] = df['title'].str.split().str.len()
    
    # Fill any remaining NaN in word counts if they exist
    df['abstract_word_count'].fillna(0, inplace=True)
    df['title_word_count'].fillna(0, inplace=True)

    print(f"Finished cleaning. Using {len(df)} papers for analysis.")
    
    # Create visualizations
    create_publications_by_year_plot(df)
    create_top_journals_plot(df)
    create_word_count_distributions(df)
    create_source_distribution(df)
    
    # Print summary
    print_analysis_summary(df)
    
    print("\nDone! Check the PNG files.")

if __name__ == "__main__":
    main()
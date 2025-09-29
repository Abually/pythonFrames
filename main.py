import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import streamlit as st

# --- Data Loading ---
df = pd.read_csv('metadata.csv')
st.title("CORD-19 Metadata Exploration")
st.write("Sample of the data:")
st.dataframe(df.head())

# --- Basic Exploration ---
st.header("Basic Data Exploration")
st.write(f"Shape: {df.shape}")
st.write("Data Types:")
st.write(df.dtypes)
st.write("Missing Values:")
st.write(df.isnull().sum())
st.write("Basic Statistics:")
st.write(df.describe())

# --- Data Cleaning ---
# Identify columns with many missing values
missing = df.isnull().mean()
st.write("Columns with >50% missing values:")
st.write(missing[missing > 0.5])

# Drop columns with >50% missing
df_clean = df.drop(columns=missing[missing > 0.5].index)

# Fill missing values in important columns
df_clean['abstract'] = df_clean['abstract'].fillna('')

# --- Prepare Data ---
df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
df_clean['year'] = df_clean['publish_time'].dt.year
df_clean['abstract_word_count'] = df_clean['abstract'].apply(lambda x: len(str(x).split()))

# --- Analysis ---
st.header("Analysis")
year_counts = df_clean['year'].value_counts().sort_index()
st.write("Papers by Year:")
st.bar_chart(year_counts)

top_journals = df_clean['journal'].value_counts().head(10)
st.write("Top Journals:")
st.bar_chart(top_journals)

# Word frequency in titles
from collections import Counter
import re
titles = ' '.join(df_clean['title'].dropna().astype(str))
words = re.findall(r'\w+', titles.lower())
common_words = Counter(words).most_common(20)
st.write("Most Frequent Words in Titles:")
st.write(common_words)

# --- Visualizations ---
st.header("Visualizations")

# Publications over time
fig, ax = plt.subplots()
year_counts.plot(kind='line', ax=ax)
plt.xlabel('Year')
plt.ylabel('Number of Publications')
plt.title('Publications Over Time')
st.pyplot(fig)

# Bar chart of top journals
fig2, ax2 = plt.subplots()
top_journals.plot(kind='bar', ax=ax2)
plt.xlabel('Journal')
plt.ylabel('Number of Publications')
plt.title('Top Publishing Journals')
st.pyplot(fig2)

# Word cloud of titles
wc = WordCloud(width=800, height=400, background_color='white').generate(titles)
fig3, ax3 = plt.subplots()
ax3.imshow(wc, interpolation='bilinear')
ax3.axis('off')
st.pyplot(fig3)

# Distribution by source
if 'source_x' in df_clean.columns:
    source_counts = df_clean['source_x'].value_counts()
    fig4, ax4 = plt.subplots()
    source_counts.plot(kind='bar', ax=ax4)
    plt.xlabel('Source')
    plt.ylabel('Paper Count')
    plt.title('Distribution by Source')
    st.pyplot(fig4)

# --- Interactive Widgets ---
st.sidebar.header("Filters")
year_filter = st.sidebar.slider("Select Year", int(df_clean['year'].min()), int(df_clean['year'].max()), int(df_clean['year'].min()))
filtered = df_clean[df_clean['year'] == year_filter]
st.write(f"Sample Data for Year {year_filter}:")
st.dataframe(filtered.head())
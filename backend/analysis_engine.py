# --- 0. INSTALL NECESSARY LIBRARIES ---
# You may need to run this in your terminal:
# pip install openai newspaper3k serpapi-google-search pandas matplotlib langchain langchain-openai langchain_community faiss-cpu sentence-transformers
# pip install praw tweepy youtube-transcript-api youtube-search-python
# This is My Machine 

import os
import json
import re
import praw
import tweepy
from openai import OpenAI
from newspaper import Article
from serpapi import GoogleSearch
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from dotenv import load_dotenv


# LangChain components for RAG
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_openai import ChatOpenAI
from langchain import hub



load_dotenv()
# --- 1. CONFIGURATION ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

X_BEARER_TOKEN = os.getenv("X_BEARER_TOKEN")
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT")


client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

# --- 2. DATA FETCHING FUNCTIONS ---

def get_news_urls(query, num_results=5):
    """Fetches news article URLs for a given query using SerpApi."""
    print(f"🔎 Searching Google News for: '{query}'...")
    try:
        search = GoogleSearch({ "q": query, "engine": "google_news", "api_key": os.environ["SERPAPI_API_KEY"] })
        results = search.get_dict()
        urls = [news.get("link") for news in results.get("news_results", [])[:num_results] if news.get("link")]
        print(f"✅ Found {len(urls)} URLs from Google News.")
        return urls
    except Exception as e:
        print(f"❌ Error fetching URLs from SerpApi: {e}")
        return []

def scrape_article(url):
    """Scrapes a single news article. Returns a dictionary or None."""
    try:
        article = Article(url)
        article.download()
        article.parse()
        if len(article.text) < 250:
            return None
        source_match = re.search(r'https?://(?:www\.)?([^/]+)', url)
        source = source_match.group(1) if source_match else "Unknown Source"
        return {"title": article.title, "text": article.text, "url": url, "source": source}
    except Exception:
        return None

def get_reddit_posts(reddit_client, subreddit, query, num_results=3):
    """Fetches top Reddit posts from a subreddit matching a query."""
    print(f"🔎 Searching r/{subreddit} for: '{query}'...")
    all_posts = []
    if not reddit_client:
        print("⚠️ Reddit client not initialized. Skipping Reddit search.")
        return []
    try:
        submissions = reddit_client.subreddit(subreddit).search(query, sort='relevance', limit=num_results)
        for post in submissions:
            full_content = post.title + "\n\n" + post.selftext
            if len(full_content) > 100:
                all_posts.append({
                    'source_type': 'Reddit',
                    'content': full_content,
                    'metadata': {'title': post.title, 'url': post.url, 'source_name': f"r/{subreddit}"}
                })
    except Exception as e:
        print(f"❌ Error fetching from Reddit: {e}")
    print(f"✅ Found {len(all_posts)} posts from Reddit.")
    return all_posts

def get_twitter_data(twitter_client, query, num_results=20):
    """Fetches recent tweets matching a query."""
    print(f"🔎 Searching X/Twitter for: '{query}'...")
    all_tweets = []
    if not twitter_client:
        print("⚠️ X/Twitter client not initialized. Skipping X/Twitter search.")
        return []
    try:
        response = twitter_client.search_recent_tweets(query + " -is:retweet", max_results=num_results, tweet_fields=["public_metrics", "created_at"])
        if response.data:
            for tweet in response.data:
                all_tweets.append({
                    'source_type': 'X / Twitter',
                    'content': tweet.text,
                    'metadata': {
                        'title': f"Tweet by user",
                        'url': f"https://twitter.com/anyuser/status/{tweet.id}",
                        'source_name': 'X / Twitter'
                    }
                })
    except Exception as e:
        print(f"❌ Error fetching from X/Twitter: {e}")
    print(f"✅ Found {len(all_tweets)} tweets from X/Twitter.")
    return all_tweets


# --- 3. AI ANALYSIS FUNCTIONS ---

# MODIFICATION 1: ADDED 'tone' PARAMETER AND DYNAMIC PROMPT LOGIC
def analyze_article_text(text, tone: str = "neutral"):
    """Analyzes text for summary, sentiment, and bias using an LLM with a specific tone."""
    
    # Dictionary to map tone keys to specific LLM instructions for the summary
    summary_instructions = {
        "neutral": "A concise, neutral summary (2-3 sentences).",
        "simple": "A summary explaining the main points in very simple language, as if for a 10-year-old.",
        "fact-only": "A bulleted list of verifiable facts from the text. Omit all opinions and speculative language.",
        "deep-dive": "A detailed summary covering the key arguments, evidence presented, and potential implications. Be thorough.",
        "bullets": "A quick, scannable list of the most important key points as bullet points."
    }
    
    # Get the instruction for the chosen tone, defaulting to neutral if not found
    summary_instruction = summary_instructions.get(tone, summary_instructions["neutral"])
    
    model_to_use = "openai/gpt-3.5-turbo"
    prompt = f"""
    Analyze the following text.
    Provide your analysis in a JSON format with the following exact keys:
    - "summary": {summary_instruction}
    - "sentiment": Classify the overall sentiment. Must be one of: "Positive", "Negative", or "Neutral".
    - "bias_score": An integer from 0 (completely neutral) to 100 (extremely biased).
    - "bias_explanation": A brief, one-sentence explanation for the bias score.
    Text:
    ---
    {text[:4000]}
    ---
    Your JSON response:
    """
    try:
        completion = client.chat.completions.create(
            model=model_to_use,
            messages=[
                {"role": "system", "content": "You are a media analysis expert. Respond only with a valid JSON object."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        return json.loads(completion.choices[0].message.content)
    except Exception as e:
        print(f"❌ Error during LLM analysis: {e}")
        return None

def generate_cross_analysis(all_analyses):
    """Generates a high-level synthesis comparing all analyzed content."""
    print("\n🔬 Performing cross-source synthesis...")
    input_text = ""
    for i, analysis in enumerate(all_analyses):
        # Ensure 'summary' key exists before accessing
        summary = analysis.get('summary', '[Summary not available]')
        input_text += f"Content {i+1} (Source: {analysis['source']}, Type: {analysis['source_type']}):\n"
        input_text += f"Summary: {summary}\n"
        input_text += f"Bias Score: {analysis['bias_score']}/100\n\n"

    prompt = f"""
    You are an expert media strategist and synthesis analyst. Your mission is to distill a clear, insightful, and unbiased meta-analysis from a collection of summaries on the same topic from various sources (formal news, social media, etc.).
    **Input Data Provided:**
    You will receive a list of summaries, each with its source type, bias score, and sentiment.
    ---
    {input_text}
    ---
    **Core Analysis Directives (You must address these points in your synthesis):**
    1.  **Key Factual Consensus:** What are the undeniable facts or core events that are consistently reported across different source types (e.g., news media and Reddit both agree that 'X' happened)?
    2.  **Narrative Divergence & Framing:** How do the narratives differ? Specifically, compare the framing used by formal news sources versus social media. Look for differences in emotional language, selective highlighting of facts, or omission of context.
    3.  **Dominant Narrative & Outliers:** What is the most common takeaway a person would get from this information? Identify the main story being told. Are there any significant outlier perspectives or contrarian views present in the data?
    4.  **Bias & Sentiment Landscape:** Briefly summarize the overall trend in bias and sentiment. Are the sources generally neutral, or is there a clear lean in one direction?
     **CRITICAL - Output Format Mandate:**
    You MUST format your entire response according to the following instruction:
    **It should be Point wise when needed , in a great manner . so every one can understand easily.**

    Begin your synthesis now.
    """
    try:
        completion = client.chat.completions.create(
            model="openai/gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}]
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"❌ Error during cross-analysis: {e}")
        return "Could not generate cross-article analysis."

# --- 4. VISUALIZATION FUNCTION ---
def visualize_all_results(analyses):
    """Creates visualizations and returns a base64 encoded image string."""
    if not analyses: return None
    df = pd.DataFrame(analyses)
    
    sentiment_colors = {"Positive": "green", "Neutral": "gray", "Negative": "red"}
    df['color'] = df['sentiment'].map(sentiment_colors)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle('Cross-Source Topic Analysis', fontsize=16)
    df_sorted_bias = df.sort_values('bias_score', ascending=True)
    ax1.barh(df_sorted_bias['source'], df_sorted_bias['bias_score'], color='skyblue')
    ax1.set_title('Bias Score (0=Neutral, 100=Biased)')
    ax1.set_xlabel('Bias Score')
    ax1.set_xlim(0, 100)
    ax2.barh(df['source'], [1] * len(df), color=df['color'], height=0.5)
    ax2.set_title('Sentiment Analysis')
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color=c, lw=4, label=s) for s, c in sentiment_colors.items()]
    ax2.legend(handles=legend_elements, loc='upper right')
    ax2.set_xticks([])
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close(fig)
    data = base64.b64encode(buf.getbuffer()).decode("ascii")
    return f"data:image/png;base64,{data}"

# --- 5. RAG SETUP ---
def setup_rag_chain_multi_source(all_content_data):
    """Builds a LangChain RAG chain from a list of standardized content dictionaries."""
    print("\n🛠️ Building multi-source knowledge base for Q&A...")
    documents = []
    for item in all_content_data:
        doc = Document(
            page_content=item['content'],
            metadata={
                "source": item['metadata']['source_name'],
                "title": item['metadata']['title'],
                "url": item['metadata']['url'],
                "type": item['source_type']
            }
        )
        documents.append(doc)

    if not documents:
        print("⚠️ No documents to add to the knowledge base.")
        return None

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    split_documents = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vectorstore = FAISS.from_documents(split_documents, embeddings)
    retriever = vectorstore.as_retriever()
    llm = ChatOpenAI(
        model_name="openai/gpt-3.5-turbo",
        openai_api_base="https://openrouter.ai/api/v1",
        openai_api_key=os.environ.get("OPENROUTER_API_KEY")
    )
    prompt = hub.pull("langchain-ai/retrieval-qa-chat")
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    print("✅ Knowledge base ready. You can now ask questions.")
    return retrieval_chain

# --- 6. MAIN WRAPPER FUNCTION ---

# MODIFICATION 2: ADDED 'tone' PARAMETER TO THE MAIN FUNCTION SIGNATURE
def run_full_analysis(query: str, reddit_client, twitter_client, tone: str = "neutral"):
    """
    Main function to run the multi-source analysis pipeline.
    Accepts a 'tone' to guide the summary generation.
    """
    
    # --- FETCH DATA FROM ALL SOURCES ---
    news_urls = get_news_urls(query, num_results=5)
    scraped_articles_data = [scrape_article(url) for url in news_urls]

    scraped_articles = [{
        'source_type': 'Google News',
        'content': article['text'],
        'metadata': {'title': article['title'], 'url': article['url'], 'source_name': article['source']}
    } for article in scraped_articles_data if article]

    reddit_data = get_reddit_posts(reddit_client, "askindia", query, num_results=5)
    #twitter_data = get_twitter_data(twitter_client, query, num_results=11)

    # --- COMBINE ALL DATA ---
    all_content_data = scraped_articles + reddit_data 

    if not all_content_data:
        return {"error": "No content found from any source. Please try a different query."}

    # --- PROCESS AND ANALYZE ALL CONTENT ---
    all_analyses = []
    for item in all_content_data:
        print(f"\n--- Analyzing {item['source_type']} from: {item['metadata']['source_name']} with '{tone}' tone ---")
        # MODIFICATION 3: PASS THE 'tone' VARIABLE TO THE ANALYSIS FUNCTION
        analysis_result = analyze_article_text(item['content'], tone=tone)
        
        if analysis_result:
            analysis_result.update({
                'source': item['metadata']['source_name'], 'source_type': item['source_type'],
                'title': item['metadata']['title'], 'url': item['metadata']['url']
            })
            all_analyses.append(analysis_result)
            print(f"✅ Analysis complete.")

    if not all_analyses:
        return {"error": "Content was found, but none of it could be analyzed successfully."}

    # --- GENERATE REPORTS, VISUALIZATION, AND RAG CHAIN ---
    cross_synthesis = generate_cross_analysis(all_analyses)
    chart_image_data = visualize_all_results(all_analyses)
    rag_chain = setup_rag_chain_multi_source(all_content_data)

    # --- BUNDLE ALL RESULTS INTO A DICTIONARY AND RETURN ---
    return {
        "individual_analyses": all_analyses,
        "cross_synthesis": cross_synthesis,
        "chart_image": chart_image_data,
        "rag_chain_object": rag_chain,
        "status": "success"
    }
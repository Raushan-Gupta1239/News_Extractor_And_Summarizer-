# In file: /backend/main.py
# My Communication Engine 

import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pydantic import BaseModel
import praw
import tweepy
from contextlib import asynccontextmanager

# Import the main function from your refactored script
from analysis_engine import (
    run_full_analysis,
    REDDIT_CLIENT_ID, 
    REDDIT_CLIENT_SECRET, 
    REDDIT_USER_AGENT, 
    X_BEARER_TOKEN
)

# --- Global Client Storage ---
clients = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # This code runs ONCE when the server starts up
    print("--- Server starting up: Initializing external clients ---")
    try:
        clients["reddit"] = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT
        )
        print("✅ Reddit client initialized successfully.")
    except Exception as e:
        clients["reddit"] = None
        print(f"❌ Failed to initialize Reddit client: {e}")
        
    try:
        clients["twitter"] = tweepy.Client(bearer_token=X_BEARER_TOKEN)
        print("✅ Twitter client initialized successfully.")
    except Exception as e:
        clients["twitter"] = None
        print(f"❌ Failed to initialize Twitter client: {e}")
        
    yield
    # This code runs ONCE when the server shuts down
    print("--- Server shutting down ---")
    clients.clear()


app = FastAPI(lifespan=lifespan)

# --- CORS Configuration ---
origins = ["http://localhost", "http://127.0.0.1", "null", "http://localhost:3000", "http://127.0.0.1:5500", "http://localhost:5500","http://127.0.0.1:5501"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Session Storage & Pydantic Models ---
RAG_SESSIONS = {}

# MODIFICATION 1: Update the request model to include the 'tone' field
class QueryRequest(BaseModel):
    query: str
    tone: str = "neutral" # Default to 'neutral' if not provided

class AskRequest(BaseModel):
    session_id: str
    question: str

# --- API Endpoints ---

@app.post("/analyze")
async def analyze(request: QueryRequest):
    """
    Receives a query and a tone, runs the full analysis, and returns the results.
    """
    try:
        print(f"Received analysis request for: '{request.query}' with tone: '{request.tone}'")
        
        # MODIFICATION 2: Pass the received 'tone' to the analysis engine
        results = run_full_analysis(
            query=request.query, 
            reddit_client=clients.get("reddit"),
            twitter_client=clients.get("twitter"),
            tone=request.tone 
        )
        
        if "error" in results:
            raise HTTPException(status_code=500, detail=results["error"])

        session_id = str(uuid.uuid4())
        RAG_SESSIONS[session_id] = results.get('rag_chain_object')
        
        if 'rag_chain_object' in results:
            del results['rag_chain_object']
            
        results['session_id'] = session_id
        return results

    except Exception as e:
        print(f"An error occurred in /analyze endpoint: {e}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")

@app.post("/ask")
async def ask_question(request: AskRequest):
    """
    Receives a question and a session_id to query the relevant RAG chain.
    """
    if request.session_id not in RAG_SESSIONS:
        raise HTTPException(status_code=404, detail="Invalid or expired session ID.")
        
    rag_chain = RAG_SESSIONS[request.session_id]
    if not rag_chain:
         raise HTTPException(status_code=500, detail="RAG chain not available for this session.")
         
    try:
        response = rag_chain.invoke({"input": request.question})
        return {"answer": response.get("answer", "No answer could be generated.")}
    except Exception as e:
        print(f"Error during RAG invocation: {e}")
        raise HTTPException(status_code=500, detail="Failed to get an answer from the knowledge base.")

@app.get("/")
def read_root():
    return {"message": "Multi-Source News Analyzer backend is running."}

# To run the server, use the command in your terminal:
# uvicorn main:app --reload
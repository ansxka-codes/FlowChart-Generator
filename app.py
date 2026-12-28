#embed_documents() , embed_query()\
# searches -- cosine search , dot product , euclidean distance
#Different databases for vectors -- ChromaDB , FAISS , Pinecone
# similiarity search and hierarchical summarization
#url -> video_id-> fetch transcript -> clean transcript -> combine cleaned transcript text -> divided into chunks using Recursive Character Text Splitter -> then converted those chunks into embeddings -> stored those embeddings into FAISS vector database -> we take question -> ran similiarity search -> whatever it gave we took it as context -> used that context and question in the prompt 

from dotenv import load_dotenv
from langchain.agents import create_agent
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound , VideoUnavailable , YouTubeRequestFailed
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
import streamlit.components.v1 as components
import streamlit as st
import pandas as pd 
import numpy as np
import os
import re
load_dotenv()
gemini_key=os.getenv("GEMINI_API_KEY")


st.set_page_config(
    page_title="YouTube Flowchart Generator",
    page_icon="📊",
    layout="wide"
)

st.title("Generate your Flowchart")

st.subheader("Enter your Youtube Link")
youtube_link=st.text_input("Youtube url ",placeholder="enter the url here" , label_visibility="collapsed")
youtube=YouTubeTranscriptApi()

st.subheader("What would you like to understand?")
question=st.text_area("Question " ,placeholder="enter your question here" , label_visibility="collapsed")

@st.cache_data
def fetch_transcript(video_id):
    return youtube.fetch(video_id)
if st.button("Generate"):
    if not question:
     st.error("please enter a valid question")
     st.stop()

    if not youtube_link:
            st.error("Please enter a YouTube URL.")
            st.stop()
    
    def get_youtube_id(youtube_link):
            pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
            match = re.search(pattern, youtube_link)
            return match.group(1) if match else None

    video_id = get_youtube_id(youtube_link)

    if not video_id:
        st.error("Please enter a valid YouTube URL.")
        st.stop()
    
    def clean_transcript(transcript):
        cleaned_transcript = []
    
        for snippet in transcript:
            text = snippet.text
            text = text.strip()
            text = re.sub(r'\s+', ' ', text)
            if not text:
                continue
            cleaned_transcript.append({
                "text": text,
                "start": snippet.start,
                "duration": snippet.duration
            })
        return cleaned_transcript
    with st.spinner("Generating your flowchart..."):
        try:
            fetchedTranscript=fetch_transcript(video_id)
            cleaned_transcript=clean_transcript(fetchedTranscript) 
                #print(cleaned_transcript)
        except  NoTranscriptFound:
            st.error("Transcript for the following video is not found")
            st.stop()
        except VideoUnavailable:
            st.error("The requested video is unavailable")
            st.stop()
        except YouTubeRequestFailed:
            st.error("Your youtube request has failed")
            st.stop()

        whole_transcipt=""
        for snippet in cleaned_transcript:
            whole_transcipt+=snippet["text"]+" "


        text_splitter=RecursiveCharacterTextSplitter(chunk_size=1000 , chunk_overlap=200)

        chunks=text_splitter.split_text(whole_transcipt)

        embeddings=GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
        #vectors=embeddings.embed_documents(chunks)

        vector_store = FAISS.from_texts(
            chunks,
            embeddings
        )

        #query_vector=embeddings.embed_query(question)
        search_return=vector_store.similarity_search(question , k=4)
        context=""
        for content in search_return:
            context+=content.page_content+"\n\n"
        #print(result)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """
            You are an expert at generating flowcharts.
            Return only valid Mermaid flowchart syntax.
            Do not include explanations or Markdown code fences.
            Use only the information provided in the context.
            """),

            ("human", """
            Question: {question}

            Context: {context}
            """)
        ])
        model=ChatGoogleGenerativeAI(
            model="gemini-3.8-flash" , 
        )

        chain=prompt|model
        #print("sending request to gemini")
        #print("Number of retrieved chunks:", len(search_return))
        #print("Context length:", len(context))
        result=chain.invoke({"question":question , "context":context})
        #print("gemini responded")
        mermaid_code = result.content[0]["text"]

        html_code = f"""
        <script type="module">
         import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';

        mermaid.initialize({{
        startOnLoad: true,
        theme: 'default'
        }});
        </script>
        <div class="mermaid">
        {mermaid_code}
        </div>
        """

        components.html(html_code, height=600, scrolling=True)
        #st.code(mermaid_code , language="mermaid")


# using streamlit

@st.cache_resource
def all_process(fetchedTranscript):
    
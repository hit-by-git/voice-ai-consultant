import streamlit as st
import os
from dotenv import load_dotenv
from groq import Groq
from google import genai
from streamlit_mic_recorder import mic_recorder
import io

# 1. Load Environment Variables
load_dotenv()

# 2. Initialize API Clients
try:
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
except Exception as e:
    st.error(f"API Key Error: {e}")

# 3. App UI Layout
st.set_page_config(page_title="Voice AI Consultant", layout="centered")
st.title("🎙️ Voice AI Consultant")
st.write("Click the microphone to speak. I will transcribe it and generate a project plan.")

# 4. Voice Recording Component
# This widget records audio and returns it as binary data (bytes)
audio = mic_recorder(
    start_prompt="🔴 Start Recording",
    stop_prompt="Sz Stop Recording",
    key='recorder',
    just_once=True,
    use_container_width=True
)

if audio:
    # 5. Process Audio
    st.divider()
    with st.spinner("🎧 Transcribing audio..."):
        # Create a virtual file from the audio bytes
        audio_bio = io.BytesIO(audio['bytes'])
        audio_bio.name = 'audio.wav'

        # Send to Groq for Whisper Transcription
        try:
            transcription = groq_client.audio.transcriptions.create(
                file=(audio_bio.name, audio_bio),
                model="whisper-large-v3",
                response_format="text"
            )
            user_text = transcription
            st.success(f"**You said:** {user_text}")

        except Exception as e:
            st.error(f"Transcription failed: {e}")
            user_text = None

    # 6. Generate Analysis
    if user_text:
        with st.spinner("🤖 Analyzing requirements..."):
            try:
                # Prompt Engineering
                prompt = f"""
                You are a senior software architect. Analyze the following project idea:
                "{user_text}"
                
                Provide a structured response with:
                1. **Core Requirements**: Functional & Non-functional.
                2. **Tech Stack Recommendations**: Frontend, Backend, Database.
                3. **Potential Challenges**: Scalability or security risks.
                """
                
                # Send to Gemini
                response = gemini_client.models.generate_content(
                    model="gemini-3-flash-preview", 
                    contents=prompt
                )
                
                st.markdown("### 📋 Architect's Report")
                st.markdown(response.text)
                
            except Exception as e:
                st.error(f"Analysis failed: {e}")
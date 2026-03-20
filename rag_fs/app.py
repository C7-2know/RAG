import streamlit as st
from main import search

GEMINI_API_KEY = ""

# connect to Gemini API
from google import genai
client = genai.Client(api_key=GEMINI_API_KEY)

model_name = "gemini-3-flash-preview"
def generate_response(prompt):
    response = client.models.generate_content(model=model_name, contents=prompt)
    return response.text

st.title("📚 RAG Search App")

query = st.text_input("Ask something:")

if query:
    results = search(query)

    for i, r in enumerate(results):
        st.write(f"### Result {i+1}")
        st.write(r.payload["text"])

    context = "\n".join([r.payload["text"] for r in results])
    prompt = f"Based on the following context, answer the question: {query}\n\nContext:\n{context}"
    llm_res = generate_response(prompt)
    # Display the LLM response with break lines
    st.write("### LLM Response")
    st.write(llm_res) 
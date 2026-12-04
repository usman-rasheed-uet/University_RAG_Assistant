import streamlit as st
import requests

st.set_page_config(page_title="Riverside University RAG Assistant", page_icon="🎓")
st.title("🎓 Riverside University Assistant")
st.markdown("Ask questions about university policies, fees, and admissions.")

# Sidebar for RBAC
st.sidebar.header("Security Settings")
role = st.sidebar.selectbox("Select your role:", ["student", "staff", "examiner"])
st.sidebar.info(f"You are logged in as a **{role}**. Restricted documents will be hidden if you are a student.")

# Main chat interface
question = st.text_input("Your Question:", placeholder="What is the in-state tuition for 2025?")
top_k = st.slider("Number of documents to retrieve (top-k):", 1, 5, 3)

if st.button("Ask") and question:
    with st.spinner("Searching and generating answer..."):
        try:
            # Call the FastAPI backend
            response = requests.post(
                "http://127.0.0.1:8000/ask",
                json={"question": question, "top_k": top_k},
                headers={"X-Role": role}
            )
            data = response.json()
            
            # Display answer
            if data.get("abstained"):
                st.warning(data["answer"])
            else:
                st.success(data["answer"])
                
            # Display citations
            if data.get("citations"):
                st.subheader("📚 Citations")
                for c in data["citations"]:
                    st.write(f"- **{c['label']}**: `{c['source']}`")
                    
        except Exception as e:
            st.error(f"Error connecting to API: {e}")

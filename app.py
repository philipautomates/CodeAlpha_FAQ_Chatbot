import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Updated the Name here!
st.title("Monoform AI 🤖")
st.write("Welcome! Ask me anything about how to use AI for your studies.")

# 2. Expanded Knowledge Base
faq_dictionary = {
    "What does this business do?": "We teach students how to leverage AI tools to optimize their learning, build smarter study workflows, and save massive amounts of time.",
    "Can AI help me read faster?": "Absolutely. By teaching you how to use AI to summarize texts and extract core concepts, you can easily digest heavy material and consistently hit goals like covering 100 pages for a 2 hour session.",
    "Is using AI for studying considered cheating?": "Not at all! We focus on using AI as a personal tutor to test your knowledge and explain complex topics, rather than using it to do the work for you.",
    "What tools do you actually teach?": "We focus on practical, everyday tools like ChatGPT for brainstorming, Notion AI for organizing study notes, and specialized apps for generating smart flashcards.",
    "Do I need to know how to code?": "No programming experience is required! We focus on 'prompt engineering'—which just means learning how to talk to the AI to get the best educational results.",
    
    # --- NEW QUESTIONS ADDED BELOW ---
    "How much do your courses cost?": "We offer a variety of free starter guides, as well as premium masterclasses. Type 'pricing' to see our latest tiers!",
    "How quickly will I see results?": "Most students start seeing a massive reduction in their study time within the very first week of applying our core AI prompt strategies."
}

questions = list(faq_dictionary.keys())

user_question = st.chat_input("Type your question here...")

if user_question:
    all_text = questions + [user_question]
    
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_text)
    
    similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
    
    best_match_index = similarity_scores.argmax()
    best_score = similarity_scores[0][best_match_index]
    
    if best_score > 0.2:
        best_question = questions[best_match_index]
        answer = faq_dictionary[best_question]
        
        st.chat_message("user").write(user_question)
        st.chat_message("assistant").write(answer)
    else:
        st.chat_message("user").write(user_question)
        st.chat_message("assistant").write("I'm sorry, I don't understand that question yet. Try asking about our tools, reading strategies, or coding requirements!")
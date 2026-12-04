'Update (version 5): the trainer session is improved only one chat session for each trainer session, we pre laod the section explanation in the streamlit session state and then pass the context and make up the chat history, this flow uses 50% less api calls then the 4th version '

from __future__ import annotations
import pathlib, os, json, re
import streamlit as st
from dotenv import load_dotenv, set_key, find_dotenv
import pandas as pd
import streamlit.components.v1 as components
import traceback

# -------------------------------------------------------------------
# Backend import
# -------------------------------------------------------------------
try:
    import backend as backend
    from backend import TrainerSession

except ImportError as e:
    st.error(f"Failed to import backend: {e}")
    st.stop()

# -------------------------------------------------------------------
# Session-state keys (Fixed duplicates)
# -------------------------------------------------------------------
ss = st.session_state
ss.setdefault("chat_hist", {})          # {(key): list[dict]}
ss.setdefault("trainer_state", None)   # dict or None
ss.setdefault("pd_active", None)       # (course, role) for Product Details
ss.setdefault("cmp_active", None)      # list[str] for Compare mode
ss.setdefault("quiz", None)            # dict for current quiz

# -------------------------------------------------------------------
# API‑key setup (same as earlier UI)
# -------------------------------------------------------------------
try:
    load_dotenv(find_dotenv())
    if not os.getenv("GOOGLE_API_KEY"):
        with st.sidebar:
            st.subheader("Google Generative AI key required")
            key_in = st.text_input("Enter key", type="password")
            if key_in:
                if len(key_in) < 30:
                    st.error("Key looks too short – check again.")
                else:
                    set_key(find_dotenv() or ".env", "GOOGLE_API_KEY", key_in, quote_mode="never")
                    st.success("Saved. Refresh the page.")
                    st.stop()
except Exception as e:
    st.error(f"Error loading environment: {e}")
    st.stop()

# -------------------------------------------------------------------
# Streamlit config & styles
# -------------------------------------------------------------------
st.set_page_config("Simpli-Sales Buddy", layout="wide", initial_sidebar_state="expanded")

# 1) Global styles (your existing rules)
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(90deg,#8e2de2,#4a00e0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 1rem;
    }
    /* Orange sidebar background */
    [data-testid=stSidebarContent] {
        background: #1e40af !important;
    }
    /* MENU text styling - Orange SimplyBuddy style */
    .menu-title {
        color: #f97316 !important;
        font-size: 24px !important;
        font-weight: 600 !important;
        text-align: center !important;
        margin-bottom: 20px !important;
        letter-spacing: 0.05em !important;
    }
    /* White menu radio buttons */
    .stRadio > div > label {
        background: white !important;
        color: #1e40af !important;
        padding: 8px 16px !important;
        border-radius: 8px !important;
        margin: 4px 0 !important;
        cursor: pointer !important;
    }
    .stRadio > div > label:hover {
        background: #f1f5f9 !important;
    }
    /* Selected menu button */
    .stRadio > div > label[data-checked="true"] {
        background: #e2e8f0 !important;
        font-weight: bold !important;
    }
    /* Orange End Session button */
    .stButton button {
        background: #f97316 !important;
        color: white !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
    }
    .stButton button:hover {
        background: #ea580c !important;
    }
    /* Secondary button styles */
    .stButton button {
        background: #4a00e0;
        color: #fff;
        border-radius: 6px;
        padding: 0.5rem 1rem;
    }
    .stButton button:hover {
        background: #8e2de2;
        color: #fff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 2) Main header
st.markdown('<div class="main-header">Simpli-Sales Buddy</div>', unsafe_allow_html=True)

# 3) ‘Menu’ label word-art tweak
st.markdown(
    """
    <style>
    /* Style only the "Menu" header in the sidebar */
    .stRadio > label {
        text-transform: uppercase !important;
        color: #f97316 !important;            /* bright orange */
        font-family: 'Impact', sans-serif !important;  /* word-art font */
        font-size: 1.5rem !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3) !important;
        margin-bottom: 0.5rem !important;
    }
    /* Reset inner option labels so they stay normal */
    .stRadio > div > label {
        text-transform: none !important;
        color: inherit !important;
        font-family: inherit !important;
        font-size: inherit !important;
        text-shadow: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------------
# Sidebar navigation
# -------------------------------------------------------------------
PAGES = [
    "Product Details",
    "Compare",
    "Add New Product",
    "Quiz",
    "Delete Course",
]
page = st.sidebar.radio("Menu", PAGES)
# -------------------------------------------------------------------
# Helper – version‑agnostic rerun
# -------------------------------------------------------------------
def _rerun():
    try:
        if hasattr(st, "rerun"):
            st.rerun()
        else:
            st.experimental_rerun()
    except Exception as e:
        st.error(f"Error during rerun: {e}")

# -------------------------------------------------------------------
# FIXED: Wrapper for calling chat (compatible with your backend)
# -------------------------------------------------------------------
def _ask_chat(chat, prompt: str) -> str:
    """
    Wrapper to call your backend's ask() function safely
    """
    try:
        return backend.ask(chat, prompt)
    except Exception as e:
        st.error(f"Error in chat: {e}")
        return f"Sorry, I encountered an error: {str(e)}"



# -------------------------------------------------------------------
# End-session handler in sidebar
# -------------------------------------------------------------------
with st.sidebar:
    if st.button("End Session"):
        ss.pd_active = None
        ss.trainer_state = None
        ss.quiz = None
        ss.cmp_active = None
        _rerun()

# ================================================================
# 1) Product Details
# ================================================================
if page=="Product Details":
    if ss.pd_active:
        course, role = ss.pd_active
        # ───────────────────────── TRAINER MODE (Optimized) ─────────────────────────
        if role.lower() == "trainer":
            # 1) Initialize session if needed
            if (
                ss.trainer_state is None
                or ss.trainer_state.course_key != course
            ):
                with st.spinner("Preparing trainer... 🔄"):
                    sess = backend.trainer_prepare(course)
                    ss.trainer_state = sess
                    # Initialize section content cache (section 0 = summary)
                    summary_content = f"📋 **Program Summary**\n\n{sess.summary}"
                    ss.setdefault("section_cache", {})
                    ss.section_cache[0] = summary_content
                    ss.chat_hist[("trainer", course)] = [
                        {"role": "assistant", "content": summary_content}
                    ]

            # 2) Shorthands
            sess: TrainerSession = ss.trainer_state
            hist = ss.chat_hist[("trainer", course)]
            
            # Ensure section cache exists
            ss.setdefault("section_cache", {})

            # 3) Scroll to top JavaScript (runs on each render)
            components.html(
                """
                <script>
                    window.parent.document.querySelector('section.main').scrollTo(0, 0);
                </script>
                """,
                height=0
            )

            # 4) Header: course & section progress (0 = Summary, 1-N = Sections)
            section_label = "Summary" if sess.current_section == 0 else f"Section {sess.current_section}"
            st.info(
                f"📚 Course: **{course}** | "
                f"Current: **{section_label}** | "
                f"Progress: **{sess.current_section}/{len(sess.outline_list)}**"
            )

            # 5) Render chat history
            for m in hist:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"], unsafe_allow_html=True)

            # 6) Follow-up questions
            q = st.chat_input("Ask a follow-up question …")
            if q:
                hist.append({"role": "user", "content": q})
                with st.chat_message("user"):
                    st.markdown(q)
                with st.spinner("Sam answering … 🤖"):
                    ans = backend.trainer_follow_up(sess, q)
                hist.append({"role": "assistant", "content": ans})
                _rerun()

            # 7) Navigation buttons: Previous and Next
            col1, col2, _ = st.columns([1, 1, 3])
            with col1:
                # Previous Section button (disabled on section 0)
                if sess.current_section > 0:
                    if st.button("⬅ Previous Section"):
                        prev_idx = sess.current_section - 1
                        sess.current_section = prev_idx
                        # Get from cache (should always exist for previous sections)
                        if prev_idx in ss.section_cache:
                            content = ss.section_cache[prev_idx]
                        else:
                            # Fallback: regenerate if not in cache
                            content = backend.explain_section(sess, prev_idx)
                            ss.section_cache[prev_idx] = content
                        ss.chat_hist[("trainer", course)] = [
                            {"role": "assistant", "content": content}
                        ]
                        _rerun()
            
            with col2:
                if st.button("Next Section ➜"):
                    next_idx = sess.current_section + 1
                    if next_idx > len(sess.outline_list):
                        st.success("🎉 That's the last section! Course completed.")
                        hist.append({
                            "role": "assistant",
                            "content": "🎉 **Course Complete!** You've finished all sections."
                        })
                        _rerun()
                    else:
                        # Check cache first, generate if not cached
                        if next_idx in ss.section_cache:
                            explanation = ss.section_cache[next_idx]
                        else:
                            explanation = backend.explain_section(sess, next_idx)
                            ss.section_cache[next_idx] = explanation
                        sess.current_section = next_idx
                        ss.chat_hist[("trainer", course)] = [
                            {"role": "assistant", "content": explanation}
                        ]
                        _rerun()

        # ───────────────────────── ASSISTANT MODE ─────────────────────────
        else:
            key=("assistant",course); chain_key=key+("chain",)
            if key not in ss.chat_hist:
                with st.spinner("Initializing assistant... 🤖"):
                    sys_prompt=pathlib.Path(backend.ASSISTANT_SYS_INSTR_PATH).read_text()
                    files=backend.discover_course_files()
                    idx=backend.get_or_create_index(course,files[course])
                    summary=backend.get_course_summary(idx)
                    chain=backend.init_chat(sys_prompt=sys_prompt,primer=f"Course summary:\n{summary}",course=course)
                    ss.chat_hist[key]=[]; ss.chat_hist[chain_key]=chain
            chain=ss.chat_hist[chain_key]; hist=ss.chat_hist[key]
            st.info(f"🤖 Assistant for: **{course}**")
            for m in hist:
                with st.chat_message(m["role"]): st.markdown(m["content"],unsafe_allow_html=True)
            q=st.chat_input("Ask your question …")
            if q:
                hist.append({"role":"user","content":q}); 
                with st.chat_message("user"): st.markdown(q)
                with st.spinner("Thinking … 💭"):
                    ans=_ask_chat(chain,q)
                hist.append({"role":"assistant","content":ans})
    else:

            # Course selection UI
            st.header("Product Details")
            try:
                unis = backend.list_universities()
                if not unis:
                    st.info("Catalogue empty – add a product first.")
                    st.stop()
                    
                uni = st.selectbox("University", unis)
                lps = backend.list_lps_for_uni(uni)
                if not lps:
                    st.warning("No learning paths found for this university.")
                    st.stop()
                    
                lp = st.selectbox("Learning Path", lps)
                courses = backend.filter_courses(uni=uni, lp=lp)
                if not courses:
                    st.warning("No courses for that learning path.")
                    st.stop()
                    
                course = st.selectbox("Course", courses)
                role = st.radio("Mode", ["Assistant", "Trainer"], horizontal=True)
                
                if st.button("Initialize Chat"):
                    ss.pd_active = (course, role)
                    _rerun()
                    
            except Exception as e:
                st.error(f"Error loading course data: {e}")
                st.write(f"Debug info: {traceback.format_exc()}")
                

# ================================================================
# 2) COMPARE - FIXED
# ================================================================
elif page == "Compare":
    try:
        if ss.cmp_active:
            selected = ss.cmp_active
            key = ("cmp", *sorted(selected))
            chain_key = key + ("chain",)
            
            if key not in ss.chat_hist:
                try:
                    with st.spinner("Initializing comparison... 🔄"):
                        # Load system instruction
                        sys_prompt = pathlib.Path(backend.ASSISTANT_SYS_INSTR_PATH).read_text(encoding="utf-8")
                        
                        # Create primer with course summaries
                        blocks = []
                        files = backend.discover_course_files()
                        for c in selected:
                            idx = backend.get_or_create_index(c, files[c])
                            summary_c = backend.get_course_summary(idx)
                            blocks.append(f"### Summary of {c}:\n{summary_c}")
                        
                        primer = "Comparison context – summaries of selected courses:\n\n" + "\n\n".join(blocks)
                        
                        # FIXED: Use backend.init_chat with courses parameter
                        chain = backend.init_chat(
                            sys_prompt=sys_prompt,
                            primer=primer,
                            temperature=0.7,
                            courses=selected,  # This enables multi-course RAG
                        )
                        
                        ss.chat_hist[key] = []
                        ss.chat_hist[chain_key] = chain
                        
                except Exception as e:
                    st.error(f"Error initializing comparison: {e}")
                    st.write(f"Debug info: {traceback.format_exc()}")
                    ss.cmp_active = None
                    st.stop()

            hist = ss.chat_hist[key]
            chain = ss.chat_hist[chain_key]
            
            # Header with back button
            col1, col2 = st.columns([1, 4])
            with col1:
                if st.button("⟵ Back"):
                    ss.cmp_active = None
                    _rerun()
            with col2:
                st.info(f"🔍 Comparing: **{', '.join(selected)}**")

            # Display chat history
            for m in hist:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"], unsafe_allow_html=True)

            # Chat input
            q = st.chat_input("Ask a comparison question …")
            if q:
                try:
                    hist.append({"role": "user", "content": q})
                    with st.chat_message("user"):
                        st.markdown(q)
                    with st.spinner("Analyzing courses … 🔍"):
                        # FIXED: Use backend.ask instead of chain.predict
                        ans = _ask_chat(chain, q)
                    hist.append({"role": "assistant", "content": ans})
                    with st.chat_message("assistant"):
                        st.markdown(ans)
                        
                except Exception as e:
                    st.error(f"Error processing comparison question: {e}")
                    st.write(f"Debug info: {traceback.format_exc()}")

        else:
            # Course selection UI for comparison
            st.header("Compare Courses")
            try:
                mode = st.radio("Filter by", ["University", "Learning Path", "All"], horizontal=True)
                
                if mode == "University":
                    unis = backend.list_universities()
                    if not unis:
                        st.info("No universities found.")
                        st.stop()
                    uni = st.selectbox("University", unis)
                    pool = backend.filter_courses(uni=uni)
                elif mode == "Learning Path":
                    lps = backend.list_lps()
                    if not lps:
                        st.info("No learning paths found.")
                        st.stop()
                    lp = st.selectbox("Learning Path", lps)
                    pool = backend.filter_courses(lp=lp)
                else:
                    pool = backend.filter_courses()
                    search = st.text_input("Search courses …")
                    if search:
                        pool = [c for c in pool if search.lower() in c.lower()]
                
                if not pool:
                    st.warning("No courses available for comparison.")
                    st.stop()
                    
                sel = st.multiselect("Select ≥2 courses to compare", pool)
                
                if len(sel) >= 2:
                    if st.button("Initialize Comparison"):
                        ss.cmp_active = sel
                        _rerun()
                elif len(sel) == 1:
                    st.info("Select at least 2 courses to compare.")
                    
            except Exception as e:
                st.error(f"Error in compare selection: {e}")
                st.write(f"Debug info: {traceback.format_exc()}")
                
    except Exception as e:
        st.error(f"Unexpected error in Compare: {e}")
        st.write(f"Debug info: {traceback.format_exc()}")

# ================================================================
# 3) ADD NEW PRODUCT
# ================================================================
elif page == "Add New Product":
    try:
        st.header("Add New Course (.txt)")
        
        upl = st.file_uploader("Upload a .txt file", type=["txt"])
        if upl:
            # Preview file content
            content = upl.read().decode('utf-8')
            with st.expander("Preview file content"):
                st.text_area("File content:", content[:1000] + ("..." if len(content) > 1000 else ""), height=200)
            
            # Save file to courses directory
            save_path = backend.COURSE_DIR / upl.name
            with open(save_path, "wb") as f:
                f.write(upl.getvalue())
            
            # Parse default values
            default_key = pathlib.Path(upl.name).stem
            uni_def, lp_def = backend.parse_filename(default_key)
            
            # Input fields
            course_key = st.text_input("Course key", default_key)
            uni = st.text_input("University", uni_def)
            lp = st.text_input("Learning Path", lp_def)
            
            if st.button("Register & Index", key="add_course_btn"):
                if course_key and uni and lp:
                    try:
                        with st.spinner("Indexing course... This may take a moment... 🔄"):
                            success = backend.add_course(pathlib.Path(save_path), course_key, uni, lp)
                        if success:
                            st.success(f"✅ Course '{course_key}' indexed and added successfully!")
                        else:
                            st.error("❌ Failed to add course. Check logs.")
                    except Exception as e:
                        st.error(f"Error adding course: {e}")
                        st.write(f"Debug info: {traceback.format_exc()}")
                else:
                    st.warning("Please fill in all fields.")
                    
    except Exception as e:
        st.error(f"Unexpected error in Add New Product: {e}")
        st.write(f"Debug info: {traceback.format_exc()}")

# ================================================================
# 4) QUIZ - FIXED VERSION WITH REPOSITIONED NEXT BUTTON
# ================================================================
elif page == "Quiz":
    try:
        st.header("Quiz Corner 📝")
        files = backend.discover_course_files()

        if ss.quiz is None:
            # Course selection
            if not files:
                st.info("No courses available for quiz generation.")
                st.stop()
                
            course = st.selectbox("Select Course", sorted(files.keys()), key="quiz_select")
            
            if course and st.button("Generate Quiz »", key="gen_quiz"):
                try:
                    with st.spinner("Generating quiz questions... 🤖"):
                        path = pathlib.Path(files[course])
                        text = path.read_text(encoding="utf-8")
                        qs, key_letters = backend.generate_quiz(text)
                    
                    ss.quiz = {
                        "course": course, 
                        "qs": qs, 
                        "key": key_letters, 
                        "ans": [None]*len(qs), 
                        "step": 0
                    }
                    _rerun()
                    
                except Exception as e:
                    st.error(f"Error generating quiz: {e}")
                    st.write(f"Debug info: {traceback.format_exc()}")

        if ss.quiz is not None:
            try:
                qstate = ss.quiz
                qs = qstate["qs"]
                total = len(qs)
                step = qstate["step"]

                # Fixed header section with course name and progress
                with st.container():
                    st.info(f"📚 Quiz for: **{qstate['course']}**")
                    progress = min((step) / total, 1.0) if total > 0 else 0
                    st.progress(progress)
                
                if step >= total:
                    # Show results in scrollable container
                    with st.container():
                        letters = []
                        for i, (q, ans) in enumerate(zip(qs, qstate["ans"])):
                            if ans and ans in q.options:
                                letter_idx = q.options.index(ans)
                                letters.append(chr(ord("a") + letter_idx))
                            else:
                                letters.append("_")
                        
                        result = backend.evaluate_quiz(qs, qstate["key"], "".join(letters))
                        
                        st.success(f"🏁 Quiz Complete! Score: **{result['score']}**")
                        
                        # Results table with height constraint for scrolling
                        df = pd.DataFrame([
                            {
                                "Question": d["question"], 
                                "Your Answer": d["yourAnswer"] or "Not answered", 
                                "Correct": d["correctLetter"].upper(), 
                                "Result": "✅" if d["isCorrect"] else "❌"
                            }
                            for d in result["details"]
                        ])
                        st.dataframe(df, height=400, use_container_width=True)
                    
                    # Fixed bottom buttons
                    st.markdown("---")
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("🔄 Retake Quiz", key="retake_quiz", use_container_width=True):
                            ss.quiz = None
                            _rerun()
                    with col2:
                        if st.button("🏠 Return to Menu", key="return_menu", use_container_width=True):
                            ss.quiz = None
                            _rerun()
                            
                else:
                    # Get current question
                    q = qs[step]
                    
                    # Main content area with scrollable question section
                    with st.container():
                        # Question header
                        st.markdown(f"### Question {step+1}/{total}")
                        
                        # Scrollable question content area
                        with st.container():
                            # Use markdown with custom height for long questions
                            question_container = st.container()
                            with question_container:
                                # Display question text in a scrollable area
                                st.markdown(
                                    f"""
                                    <div style="
                                        max-height: 300px; 
                                        overflow-y: auto; 
                                        padding: 15px; 
                                        border: 1px solid #ddd; 
                                        border-radius: 8px; 
                                        background-color: #f8f9fa;
                                        margin-bottom: 20px;
                                    ">
                                        <strong>{q.questionText}</strong>
                                    </div>
                                    """, 
                                    unsafe_allow_html=True
                                )
                        
                        # Answer options in fixed container
                        st.markdown("**Select your answer:**")
                        opts = ["⬜ Choose an answer"] + q.options
                        current_answer = qstate["ans"][step]
                        default_idx = 0 if current_answer is None else (opts.index(current_answer) if current_answer in opts else 0)
                        
                        # Answer options with consistent spacing
                        choice = st.radio(
                            "", 
                            opts, 
                            index=default_idx, 
                            key=f"choice_{step}",
                            label_visibility="collapsed"
                        )
                        
                        # Update answer if changed
                        if choice != "⬜ Choose an answer":
                            qstate["ans"][step] = choice
                    
                    # Fixed navigation buttons at bottom
                    st.markdown("---")
                    
                    # Create a fixed-height container for navigation buttons
                    nav_container = st.container()
                    with nav_container:
                        col1, col2, col3 = st.columns([1, 1, 1])
                        
                        with col1:
                            if step > 0:
                                if st.button("⬅️ Previous", key="prev_btn", use_container_width=True):
                                    qstate["step"] = max(0, step - 1)
                                    _rerun()
                            else:
                                # Empty button to maintain layout consistency
                                st.button("", key="prev_placeholder", disabled=True, use_container_width=True)
                        
                        with col2:
                            if step < total - 1:
                                if st.button("Next ➡️", key="next_btn", use_container_width=True):
                                    qstate["step"] = min(step + 1, total - 1)
                                    _rerun()
                            else:
                                # Empty button to maintain layout consistency
                                st.button("", key="next_placeholder", disabled=True, use_container_width=True)
                        
                        with col3:
                            if st.button("📋 Submit Quiz", key="submit_all", use_container_width=True):
                                qstate["step"] = total
                                _rerun()
                    
                    # Add some bottom padding
                    st.markdown("<br>", unsafe_allow_html=True)
                            
            except Exception as e:
                st.error(f"Error in quiz handling: {e}")
                st.write(f"Debug info: {traceback.format_exc()}")
                
    except Exception as e:
        st.error(f"Unexpected error in Quiz: {e}")
        st.write(f"Debug info: {traceback.format_exc()}")
# ================================================================
# 5) DELETE COURSE
# ================================================================
elif page == "Delete Course":
    try:
        st.header("Delete a Course")
        courses = sorted(backend.filter_courses())
        
        if not courses:
            st.info("No courses available to delete.")
        else:
            victim = st.selectbox("Select course to delete", courses)
            
            # Show course info
            with st.expander("Course Information"):
                try:
                    files = backend.discover_course_files()
                    if victim in files:
                        path = pathlib.Path(files[victim])
                        content = path.read_text(encoding="utf-8")
                        st.text_area("Course content preview:", content[:500] + ("..." if len(content) > 500 else ""), height=150)
                    
                    uni, lp = backend.parse_filename(victim)
                    st.write(f"**University:** {uni}")
                    st.write(f"**Learning Path:** {lp}")
                except Exception as e:
                    st.write(f"Could not load course info: {e}")
            
            # Confirmation
            st.warning("⚠️ This action cannot be undone. The course file, index, and catalog entry will be permanently deleted.")
            
            if st.checkbox("I understand this is permanent and cannot be undone"):
                if st.button("🗑️ Delete Course", type="primary"):
                    try:
                        with st.spinner("Deleting course..."):
                            success = backend.delete_course(victim)
                        if success:
                            st.success(f"✅ Course '{victim}' deleted successfully.")
                            _rerun()
                        else:
                            st.error("❌ Error deleting course. Check logs.")
                    except Exception as e:
                        st.error(f"Error deleting course: {e}")
                        st.write(f"Debug info: {traceback.format_exc()}")
                        
    except Exception as e:
        st.error(f"Unexpected error in Delete Course: {e}")
        st.write(f"Debug info: {traceback.format_exc()}")

# ================================================================
# FOOTER
# ================================================================
st.markdown("---")
st.markdown("*Simpli-Sales Buddy - Enhanced Learning Platform*")
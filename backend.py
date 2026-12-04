'Update (version 5): the trainer session is improved only one chat session for each trainer session, we pre laod the section explanation in the streamlit session state and then pass the context and make up the chat history, this flow uses 50% less api calls then the 4th version '

from __future__ import annotations
import os, pathlib, json, re, traceback, random, time
from typing import Dict, List, Tuple, Optional

import google.genai as genai
from google.genai.types import GenerateContentConfig
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from dotenv import load_dotenv
from pydantic import BaseModel

from typing import Dict, List, Optional, Any
from pydantic import BaseModel

# Make sure these are already imported elsewhere in your module:
# get_or_create_index, get_course_summary, init_chat, ask, retrieve,
# discover_course_files, _load_text, _parse_outline, TRAINER_SYS_INSTR_PATH

class TrainerSession(BaseModel):
    course_key: str
    summary: str
    outline_list: List[str]
    current_section: int
    section_context: Dict[int, str]
    chat: Any   # holds the Gemini chat instance

def trainer_prepare(course_key: str) -> TrainerSession:
    # 1. Load/index the course and get summary
    files = discover_course_files()
    store = get_or_create_index(course_key, files[course_key])
    summary = get_course_summary(store)

    # 2. Spin up one Gemini chat with system instructions
    sys_txt = _load_text(TRAINER_SYS_INSTR_PATH) + "\nYou are Simpli, an energetic instructor."
    chat = init_chat(sys_prompt=sys_txt, primer=summary, course=course_key)

    # 3. Generate the outline
    outline_raw = ask(chat, "Convert the summary into a numbered outline of section titles only.")
    outline_list = _parse_outline(outline_raw)

    # 4. Pre-cache FAISS contexts for each section
    section_context: Dict[int, str] = {}
    for i, title in enumerate(outline_list, start=1):
        section_context[i] = retrieve(f"Explain Section {i}: {title}", store, k=4)

    return TrainerSession(
        course_key=course_key,
        summary=summary,
        outline_list=outline_list,
        current_section=0,
        section_context=section_context,
        chat=chat
    )

def explain_section(sess: TrainerSession, section: int) -> str:
    # Handle section 0 (summary)
    if section == 0:
        sess.current_section = 0
        return f"📋 **Program Summary**\n\n{sess.summary}"
    
    # Build prompt with cached context for sections 1+
    title = sess.outline_list[section - 1]
    ctx = sess.section_context[section]
    prompt = (
        f"Now teaching Section {section}: {title}.\n\n"
        f"Course summary:\n{sess.summary}\n\n"
        f"Relevant course context:\n{ctx}\n\n"
        f"Please explain Section {section} in a clear, persuasive tone."
    )
    resp = sess.chat.send_message(prompt)
    sess.current_section = section
    # Add section title header to the response
    return f"📖 **Section {section}: {title}**\n\n{resp.text.strip()}"

def trainer_follow_up(
    sess: TrainerSession,
    question: str,
    section: Optional[int] = None
) -> str:
    # Default to current_section if none specified
    sec = section or sess.current_section
    ctx = sess.section_context[sec]
    prompt = (
        f"Student asks (Section {sec}): {question}\n\n"
        f"Relevant course context:\n{ctx}"
    )
    resp = sess.chat.send_message(prompt)
    return resp.text.strip()

# ───────────────────────── Paths & constants ──────────────────────────
BASE_DIR = pathlib.Path(__file__).parent
COURSE_DIR = BASE_DIR / "COURSES"; COURSE_DIR.mkdir(exist_ok=True)
INDEX_DIR  = BASE_DIR / "faiss_indexes"; INDEX_DIR.mkdir(exist_ok=True)
CATALOG_DIR= BASE_DIR / "catalog";        CATALOG_DIR.mkdir(exist_ok=True)
CATALOG_PATH = CATALOG_DIR / "catalog.json"

TRAINER_SYS_INSTR_PATH   = BASE_DIR / "SYSTEM_INSTRUCTION" / "trainer.txt"
ASSISTANT_SYS_INSTR_PATH = BASE_DIR / "SYSTEM_INSTRUCTION" / "assistant.txt"
QUIZ_SYS_INSTR_PATH      = BASE_DIR / "SYSTEM_INSTRUCTION" / "quiz.txt"

HEADER_RE = re.compile(r"^(Section\s+\d+[:.]|#+)\s*")

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY") or ""
if not API_KEY:
    raise RuntimeError("GOOGLE_API_KEY env not set")

client = genai.Client(api_key=API_KEY)  # Native Gemini client
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=API_KEY)

# ───────────────────────── Caches ─────────────────────────────────────
index_cache: Dict[str, FAISS] = {}

# ───────────────────────── Rate Limiter ───────────────────────────────
class RateLimiter:
    def __init__(self, calls_per_minute=10):
        self.calls_per_minute = calls_per_minute
        self.calls = []
    
    def wait_if_needed(self):
        now = time.time()
        # Remove calls older than 1 minute
        self.calls = [call_time for call_time in self.calls if now - call_time < 60]
        
        if len(self.calls) >= self.calls_per_minute:
            sleep_time = 60 - (now - self.calls[0])
            if sleep_time > 0:
                print(f"⏳ Rate limit reached. Waiting {sleep_time:.1f} seconds...")
                time.sleep(sleep_time)
        
        self.calls.append(now)

rate_limiter = RateLimiter(calls_per_minute=15)  # Conservative limit

# ───────────────────────── Catalog helpers ────────────────────────────

def _load_catalog():
    if CATALOG_PATH.exists():
        try:
            return json.loads(CATALOG_PATH.read_text())
        except json.JSONDecodeError:
            pass
    return {}

def _save_catalog(cat):
    CATALOG_PATH.write_text(json.dumps(cat, indent=2))

def register_course(course, uni, lp):
    cat = _load_catalog(); cat.setdefault(uni, {}).setdefault(lp, [])
    if course not in cat[uni][lp]:
        cat[uni][lp].append(course); _save_catalog(cat)

def _purge_catalog_entry(course):
    cat = _load_catalog(); uni, lp = parse_filename(course)
    if course in cat.get(uni, {}).get(lp, []):
        cat[uni][lp].remove(course)
        if not cat[uni][lp]: del cat[uni][lp]
        if not cat[uni]: del cat[uni]
        _save_catalog(cat)

# ───────────────────────── Discovery lists ───────────────────────────

def discover_course_files():
    return {p.stem: str(p) for p in COURSE_DIR.glob("*.txt")}

_DEFAULT_COURSES = discover_course_files()

list_universities = lambda: sorted(_load_catalog().keys())
list_lps_for_uni  = lambda uni: sorted(_load_catalog().get(uni, {}).keys())
list_lps          = lambda: sorted({lp for u in _load_catalog().values() for lp in u})

def filter_courses(uni: str = "", lp: str = ""):
    cat = _load_catalog()
    if uni and lp:
        return cat.get(uni, {}).get(lp, [])
    if uni:
        return [c for lps in cat.get(uni, {}).values() for c in lps]
    if lp:
        return [c for u in cat.values() for c in u.get(lp, [])]
    return [c for u in cat.values() for lps in u.values() for c in lps]

# ───────────────────────── Filename helpers ───────────────────────────

def parse_filename(stem):
    parts = re.split(r"[_.-]", stem, maxsplit=1)
    return (parts[0] if parts else "Unknown-Uni", parts[1] if len(parts) == 2 else "Unknown-LP")

# ───────────────────────── Chunk helper ───────────────────────────────

def _chunk_course_file(path):
    chunks, header, buf = [], None, []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip()
            if HEADER_RE.match(line):
                if buf:
                    chunks.append(f"{header or ''}\n" + "\n".join(buf).strip())
                header, buf = line, []
            elif line:
                buf.append(line)
    if buf:
        chunks.append(f"{header or ''}\n" + "\n".join(buf).strip())
    return chunks

# ───────────────────────── Index management ───────────────────────────

def get_or_create_index(course, path):
    """Enhanced index creation with better error handling"""
    if course in index_cache:
        return index_cache[course]
    
    idx_path = INDEX_DIR / course
    
    if idx_path.exists():
        try:
            print(f"📂 Loading existing index for {course}")
            store = FAISS.load_local(
                str(idx_path), 
                embeddings=embeddings, 
                allow_dangerous_deserialization=True
            )
            index_cache[course] = store
            return store
        except Exception as e:
            print(f"❌ Failed to load existing index for {course}: {e}")
            print("🔄 Recreating index...")
    
    # Create new index
    try:
        print(f"🔨 Creating new index for {course}")
        chunks = _chunk_course_file(path)
        if not chunks:
            raise ValueError(f"No content found in {path}")
        
        docs = [Document(page_content=c) for c in chunks]
        print(f"📄 Processing {len(docs)} document chunks")
        
        # Create embeddings in batches to avoid rate limits
        batch_size = 10
        all_docs = []
        
        for i in range(0, len(docs), batch_size):
            batch = docs[i:i + batch_size]
            try:
                if i > 0:  # Add delay between batches
                    time.sleep(2)
                
                store_batch = FAISS.from_documents(batch, embeddings)
                all_docs.extend(batch)
                print(f"✅ Processed batch {i//batch_size + 1}/{(len(docs) + batch_size - 1)//batch_size}")
                
                if i == 0:
                    store = store_batch
                else:
                    store.merge_from(store_batch)
                    
            except Exception as e:
                print(f"❌ Failed to process batch {i//batch_size + 1}: {e}")
                if "quota" in str(e).lower():
                    print("⏳ Quota exceeded. Waiting 60 seconds...")
                    time.sleep(60)
                    continue
                raise
        
        store.save_local(str(idx_path))
        uni, lp = parse_filename(course)
        register_course(course, uni, lp)
        index_cache[course] = store
        print(f"✅ Successfully created and cached index for {course}")
        return store
        
    except Exception as e:
        print(f"❌ Failed to create index for {course}: {e}")
        raise RuntimeError(f"Could not create index for {course}: {e}")

# ───────────────────────── RAG helper ─────────────────────────────────

def retrieve(q, store, k=5):
    """Enhanced retrieve function with error handling and retry logic"""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Add delay between attempts to avoid rate limiting
            if attempt > 0:
                time.sleep(1)
            
            docs = store.similarity_search(q, k=k)
            result = "\n".join(
                d.page_content if len(d.page_content) <= 800 
                else d.page_content[:800] + "…" 
                for d in docs
            )
            print(f"✅ Retrieved {len(docs)} documents for query: {q[:50]}...")
            return result
            
        except Exception as e:
            print(f"❌ Retrieval attempt {attempt + 1} failed: {e}")
            if "Stream removed" in str(e) or "quota" in str(e).lower():
                if attempt < max_retries - 1:
                    print(f"🔄 Retrying in {2 ** attempt} seconds...")
                    time.sleep(2 ** attempt)
                    continue
            
            if attempt == max_retries - 1:
                print(f"⚠️ All retrieval attempts failed. Falling back to random document selection.")
                # Fallback: return some documents without similarity search
                try:
                    all_docs = list(store.docstore._dict.values())
                    if all_docs:
                        selected = random.sample(all_docs, min(k, len(all_docs)))
                        return "\n".join(
                            doc.page_content if len(doc.page_content) <= 800 
                            else doc.page_content[:800] + "…" 
                            for doc in selected
                        )
                except Exception as fallback_error:
                    print(f"❌ Fallback also failed: {fallback_error}")
                    return "Context retrieval temporarily unavailable. Please try again later."
    
    return "Context retrieval failed after multiple attempts."

# ───────────────────────── Course summary ─────────────────────────────

def get_course_summary(store, char_limit=None):
    """Enhanced course summary with better error handling"""
    try:
        text = "\n\n".join(doc.page_content for doc in store.docstore._dict.values())
        if char_limit and len(text) > char_limit:
            text = text[:char_limit] + "…"
        
        # Use native Gemini client for summaries
        config = GenerateContentConfig(
            system_instruction=[
                "Create a concise summary in bullet points. Focus on key concepts, "
                "main topics, and learning objectives. Keep it under 500 words."
            ], 
            temperature=0.3,
            max_output_tokens=1000
        )
        
        chat = client.chats.create(model="gemini-2.0-flash", config=config)
        response = chat.send_message(text)
        return response.text.strip()
        
    except Exception as e:
        print(f"❌ Summary generation failed: {e}")
        # Fallback to a simple text truncation
        try:
            all_text = "\n\n".join(doc.page_content for doc in store.docstore._dict.values())
            return f"Course Content Preview:\n\n{all_text[:1000]}..."
        except:
            return "Course summary unavailable. Please try refreshing the page."

# ───────────────────────── Native Gemini Chat Implementation ─────────────

def init_chat(
    sys_prompt: str | None = None,
    *,
    model: str = "gemini-2.0-flash",
    temperature: float = 0.7,
    primer: str | None = None,
    streaming: bool = True,
    course: str | None = None,
    courses: list[str] | None = None,
):
    """
    Initialize a Gemini chat with proper system instructions using Google's native SDK.
    Returns a chat object with attached RAG stores.
    """
    
    # Build the complete system instruction
    full_system_instruction = ""
    if sys_prompt:
        full_system_instruction += sys_prompt
    if primer:
        full_system_instruction += f"\n\nAdditional Context:\n{primer}"
    
    # Validation
    if course is not None and courses is not None:
        raise ValueError("Provide only one of `course` or `courses`, not both.")
    
    # Create the chat configuration with system instruction
    config = GenerateContentConfig(
        system_instruction=full_system_instruction,
        temperature=temperature,
        max_output_tokens=8192

    )
    
    # Create the chat using Google's native client
    chat = client.chats.create(model=model, config=config)
    
    # Add conversation history storage
    chat._conversation_history = []
    
    # Setup RAG components
    if course is not None:
        # Single-course mode
        files = discover_course_files()
        if course not in files:
            raise ValueError(f"Course key '{course}' not found in discover_course_files()")
        store = get_or_create_index(course, files[course])
        chat._rag_store = store
        chat._rag_mode = "single"
        chat._rag_course = course
        
    elif courses is not None:
        # Compare mode: multiple courses
        files = discover_course_files()
        stores: dict[str, object] = {}
        for c in courses:
            if c not in files:
                raise ValueError(f"Course key '{c}' not found in discover_course_files()")
            stores[c] = get_or_create_index(c, files[c])
        chat._rag_store = stores
        chat._rag_mode = "compare"
        chat._rag_courses = courses
    else:
        # No RAG
        chat._rag_store = None
        chat._rag_mode = None
    
    return chat

def ask(chat, question: str, k: int | None = None) -> str:
    """
    Send a question to the Gemini chat with optional RAG retrieval.
    Enhanced with proper retry logic for empty responses and better error handling.
    """
    mode = getattr(chat, "_rag_mode", None)
    store = getattr(chat, "_rag_store", None)
    
    max_retries = 4
    retry_delay = 2  # Base delay in seconds
    
    for attempt in range(max_retries):
        try:
            # Apply rate limiting
            rate_limiter.wait_if_needed()
            
            # Add progressive delay between retries
            if attempt > 0:
                delay = retry_delay * (2 ** (attempt - 1))  # Exponential backoff
                print(f"🔄 Retry attempt {attempt + 1}/{max_retries} after {delay}s delay...")
                time.sleep(delay)
            
            # Construct the prompt based on mode
            if mode == "single" and store is not None:
                k_ = k or 4
                # Retrieve context and ask with context
                ctx = retrieve(question, store, k=k_)
                prompt = f"{question}\n\nRelevant course context:\n{ctx}"
                
            elif mode == "compare" and isinstance(store, dict):
                k_ = k or 3
                blocks: list[str] = []
                for course_key, course_store in store.items():
                    ctx = retrieve(question, course_store, k=k_)
                    blocks.append(f"### Context from {course_key}:\n{ctx}")
                
                combined_ctx = "\n\n".join(blocks)
                prompt = (
                    "Compare the selected courses based on the question below. "
                    "Use the contexts retrieved for each course when helpful:\n\n"
                    f"{combined_ctx}\n\n"
                    f"Question: {question}"
                )
            else:
                # No RAG: direct question
                prompt = question
            
            # Send the message - this is where the actual API call happens
            response = chat.send_message(prompt)
            
            # Check if response is valid and not empty
            if not response or not hasattr(response, 'text'):
                raise ValueError("Invalid response object received")
            
            response_text = response.text.strip() if response.text else ""
            
            # Check for empty or very short responses
            if not response_text or len(response_text) < 50:
                raise ValueError(f"Empty or too short response received (length: {len(response_text)})")
            
            # Check for common error indicators in the response
            error_indicators = [
                "i cannot", "i can't", "unable to", "cannot generate", 
                "not available", "please try again", "error occurred",
                "temporarily unavailable", "quota exceeded"
            ]
            
            if any(indicator in response_text.lower() for indicator in error_indicators):
                raise ValueError(f"Response indicates an error: {response_text[:100]}...")
            
            # Store in conversation history
            if hasattr(chat, '_conversation_history'):
                chat._conversation_history.append({
                    "user": question,
                    "assistant": response_text
                })
            
            print(f"✅ Successfully generated response (length: {len(response_text)})")
            return response_text
            
        except Exception as e:
            print(f"❌ Chat attempt {attempt + 1} failed: {e}")
            
            # Special handling for quota/rate limit errors
            if "quota" in str(e).lower() or "rate limit" in str(e).lower():
                if attempt < max_retries - 1:  # Don't wait on last attempt
                    print("⏳ API quota/rate limit exceeded. Waiting 60 seconds...")
                    time.sleep(60)
                    continue
            
            # Special handling for stream/connection errors
            if "stream removed" in str(e).lower() or "connection" in str(e).lower():
                if attempt < max_retries - 1:  # Don't wait on last attempt
                    print("🔌 Connection issue detected. Retrying with longer delay...")
                    time.sleep(5)
                    continue
            
            # For other errors, continue to next attempt if not the last one
            if attempt < max_retries - 1:
                continue
            
            # If this is the last attempt, return error message
            print(f"❌ All {max_retries} attempts failed for question: {question[:100]}...")
            return "Could not generate response after multiple attempts. Please try again later or rephrase your question."
    
    # This should never be reached due to the logic above, but just in case
    return "Could not generate response after multiple attempts. Please try again later."

# Add a predict method compatibility function
def predict(chat, input_text: str) -> str:
    """
    Compatibility function for LangChain-style predict() calls
    """
    return ask(chat, input_text)

# ───────────────────────── Trainer helpers ────────────────────────────

def _load_text(p):
    return p.read_text(encoding="utf-8") if p.is_file() else ""

def _parse_outline(text):
    titles = []
    for line in text.strip().splitlines():
        parts = line.split(".", 1)
        if len(parts) == 2 and parts[0].isdigit():
            titles.append(parts[1].strip())
    return titles



# ───────────────────────── Quiz helpers ───────────────────────────────

class Question(BaseModel):
    questionText: str
    options: list[str]
    correctAnswer: str

class QuizPayload(BaseModel):
    quiz: list[Question]

def generate_quiz(context: str) -> Tuple[List[Question], List[str]]:
    """
    Generate quiz using native Gemini with improved error handling and fallbacks
    """
    sys_txt = _load_text(QUIZ_SYS_INSTR_PATH)
    
    # First attempt: Try with strict JSON formatting
    config = GenerateContentConfig(
        system_instruction=sys_txt + "\n\nYou MUST respond with valid JSON only. No markdown formatting, no code blocks, no extra text.",
        temperature=0.1,  # Lower temperature for more consistent output
        max_output_tokens=8000
    )
    
    quiz_chat = client.chats.create(model="gemini-2.0-flash", config=config)
    
    # Truncate context if too long to avoid token limits
    if len(context) > 8000:
        context = context[:8000] + "..."
    
    prompt = f"""Generate exactly 15 multiple choice questions based on this content:

{context}

Return ONLY this JSON structure with no other text:
{{
  "quiz": [
    {{
      "questionText": "What is the main concept discussed?",
      "options": ["A) Option 1", "B) Option 2", "C) Option 3", "D) Option 4"],
      "correctAnswer": "A) Option 1"
    }}
  ]
}}

Requirements:
- Each question has exactly 4 options labeled A), B), C), D)
- correctAnswer must match one of the options exactly
- Return ONLY the JSON, no markdown, no explanations"""
    
    max_attempts = 3
    
    for attempt in range(max_attempts):
        try:
            print(f"🎯 Quiz generation attempt {attempt + 1}/{max_attempts}")
            rate_limiter.wait_if_needed()
            
            response = quiz_chat.send_message(prompt)
            raw_output = response.text.strip()
            
            print(f"📝 Raw response length: {len(raw_output)}")
            print(f"📝 First 200 chars: {raw_output[:200]}")
            
            # Clean up the response - remove markdown formatting if present
            cleaned_output = raw_output
            if "```json" in cleaned_output:
                # Extract JSON from markdown code block
                start = cleaned_output.find("```json") + 7
                end = cleaned_output.find("```", start)
                if end != -1:
                    cleaned_output = cleaned_output[start:end].strip()
            elif "```" in cleaned_output:
                # Generic code block
                start = cleaned_output.find("```") + 3
                end = cleaned_output.find("```", start)
                if end != -1:
                    cleaned_output = cleaned_output[start:end].strip()
            
            # Remove any leading/trailing whitespace and newlines
            cleaned_output = cleaned_output.strip()
            
            if not cleaned_output:
                raise ValueError("Empty response from API")
            
            # Try to parse JSON
            try:
                quiz_data = json.loads(cleaned_output)
            except json.JSONDecodeError as e:
                print(f"❌ JSON parsing failed: {e}")
                print(f"🔍 Cleaned output: {cleaned_output[:500]}")
                
                # Try to find JSON-like content in the response
                json_match = re.search(r'\{.*\}', cleaned_output, re.DOTALL)
                if json_match:
                    cleaned_output = json_match.group(0)
                    quiz_data = json.loads(cleaned_output)
                else:
                    raise
            
            # Validate the structure
            if not isinstance(quiz_data, dict) or "quiz" not in quiz_data:
                raise ValueError("Invalid quiz structure - missing 'quiz' key")
            
            if not isinstance(quiz_data["quiz"], list) or len(quiz_data["quiz"]) == 0:
                raise ValueError("Invalid quiz structure - 'quiz' must be a non-empty list")
            
            questions = []
            answer_key = []
            
            for i, q_data in enumerate(quiz_data["quiz"]):
                # Validate question structure
                required_keys = ["questionText", "options", "correctAnswer"]
                for key in required_keys:
                    if key not in q_data:
                        raise ValueError(f"Question {i+1} missing required key: {key}")
                
                # Ensure options is a list with at least 2 items
                if not isinstance(q_data["options"], list) or len(q_data["options"]) < 2:
                    raise ValueError(f"Question {i+1} must have at least 2 options")
                
                # Ensure all options are strings
                options = [str(opt) for opt in q_data["options"]]
                
                question = Question(
                    questionText=str(q_data["questionText"]),
                    options=options,
                    correctAnswer=str(q_data["correctAnswer"])
                )
                questions.append(question)
                
                # Find correct answer letter
                correct_text = q_data["correctAnswer"].lower()
                idx = -1
                for j, opt in enumerate(options):
                    if correct_text in opt.lower() or opt.lower() in correct_text:
                        idx = j
                        break
                
                if idx == -1:
                    # Fallback: use first option
                    print(f"⚠️ Could not match correct answer for question {i+1}, using option A")
                    idx = 0
                
                answer_key.append(chr(ord("a") + idx))
            
            print(f"✅ Successfully generated {len(questions)} questions")
            return questions, answer_key
            
        except Exception as e:
            print(f"❌ Attempt {attempt + 1} failed: {e}")
            if attempt < max_attempts - 1:
                print(f"🔄 Retrying in {2 ** attempt} seconds...")
                time.sleep(2 ** attempt)
                # Try with different parameters on retry
                config = GenerateContentConfig(
                    system_instruction=sys_txt + f"\n\nAttempt {attempt + 2}: Generate simple quiz questions in valid JSON format.",
                    temperature=0.3,
                    max_output_tokens=2000
                )
                quiz_chat = client.chats.create(model="gemini-2.0-flash", config=config)
            else:
                print("❌ All attempts failed, using fallback quiz generation")
                break
    
    # Fallback: Generate a simple quiz manually
    print("🔄 Using fallback quiz generation...")
    return generate_fallback_quiz(context)


def generate_fallback_quiz(context: str) -> Tuple[List[Question], List[str]]:
    """
    Fallback quiz generation when AI fails
    """
    print("📝 Generating fallback quiz...")
    
    # Extract key terms and concepts from the context
    sentences = [s.strip() for s in context.split('.') if len(s.strip()) > 20]
    if len(sentences) < 5:
        sentences = [s.strip() for s in context.split('\n') if len(s.strip()) > 20]
    
    # Take first few sentences as basis for questions
    selected_sentences = sentences[:5] if len(sentences) >= 5 else sentences
    
    questions = []
    answer_key = []
    
    for i, sentence in enumerate(selected_sentences):
        # Create a simple question based on the sentence
        words = sentence.split()
        if len(words) > 10:
            # Create a fill-in-the-blank style question
            key_word = words[len(words)//2]  # Pick a middle word
            question_text = sentence.replace(key_word, "_____", 1)
            
            options = [
                f"A) {key_word}",
                f"B) {random.choice(['concept', 'method', 'process', 'system'])}",
                f"C) {random.choice(['approach', 'technique', 'strategy', 'principle'])}",
                f"D) {random.choice(['framework', 'model', 'theory', 'practice'])}"
            ]
            
            question = Question(
                questionText=f"Fill in the blank: {question_text}?",
                options=options,
                correctAnswer=options[0]
            )
        else:
            # Create a general question
            question = Question(
                questionText=f"Based on the content, what is discussed in: '{sentence[:50]}...'?",
                options=[
                    "A) Main concept",
                    "B) Secondary idea", 
                    "C) Supporting detail",
                    "D) Conclusion"
                ],
                correctAnswer="A) Main concept"
            )
        
        questions.append(question)
        answer_key.append("a")  # All fallback questions have "a" as correct answer
    
    # Ensure we have at least 3 questions
    while len(questions) < 3:
        questions.append(Question(
            questionText="What is the main focus of this course content?",
            options=[
                "A) Educational material",
                "B) Entertainment content",
                "C) Technical documentation", 
                "D) Reference guide"
            ],
            correctAnswer="A) Educational material"
        ))
        answer_key.append("a")
    
    print(f"✅ Generated {len(questions)} fallback questions")
    return questions, answer_key

def evaluate_quiz(questions, answer_key, raw_answers):
    letters = re.findall(r"[a-z]", raw_answers.lower())
    letters += [""] * (len(answer_key) - len(letters))
    letters = letters[:len(answer_key)]
    details = []
    correct = 0
    for i, (given, corr) in enumerate(zip(letters, answer_key)):
        ok = given == corr
        if ok: correct += 1
        details.append({"question": i + 1, "yourAnswer": given or None, "correctLetter": corr, "isCorrect": ok})
    return {"score": f"{correct}/{len(answer_key)}", "details": details}

# ───────────────────────── Add / Delete wrappers ─────────────────────

def add_course(path: pathlib.Path, course_key: str | None = None, uni: str | None = None, lp: str | None = None):
    """Register & index a new course file (.txt). Returns True on success."""
    course_key = course_key or path.stem
    if not path.is_file():
        return False
    # Copy the file into the managed COURSES folder if it's not there already
    dst = COURSE_DIR / f"{course_key}{path.suffix}"
    if path.resolve() != dst.resolve():
        dst.write_bytes(path.read_bytes())
    ok = get_or_create_index(course_key, str(dst)) is not None
    if ok and uni and lp:
        register_course(course_key, uni, lp)
    return ok

def delete_course(course_key: str):
    """Remove FAISS index, source file, and catalog entry for a course."""
    try:
        # Delete index folder
        idx_path = INDEX_DIR / course_key
        if idx_path.exists():
            import shutil
            shutil.rmtree(idx_path)
        # Delete source text file
        src_file = COURSE_DIR / f"{course_key}.txt"
        if src_file.exists():
            src_file.unlink()
        # Purge from catalog & cache
        _purge_catalog_entry(course_key)
        index_cache.pop(course_key, None)
        return True
    except Exception:
        traceback.print_exc()
        return False

# ───────────────────────── Pre‑load all indices on import ─────────────
def safe_index_initialization():
    """Safely initialize all default course indexes"""
    print("🚀 Initializing course indexes...")
    failed_courses = []
    
    for ck, pth in _DEFAULT_COURSES.items():
        try:
            print(f"📚 Processing {ck}...")
            get_or_create_index(ck, pth)
            print(f"✅ {ck} ready")
        except Exception as e:
            print(f"❌ Failed to initialize {ck}: {e}")
            failed_courses.append(ck)
    
    if failed_courses:
        print(f"⚠️ Failed to initialize {len(failed_courses)} courses: {failed_courses}")
        print("💡 These courses will be skipped. Check your API quota and network connection.")
    else:
        print("✅ All courses initialized successfully!")

# Initialize on import
safe_index_initialization()

# Ensure catalog.json exists
if not CATALOG_PATH.exists():
    _save_catalog(_load_catalog())
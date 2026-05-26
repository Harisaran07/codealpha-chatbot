/* ═══════════════════════════════════════════════════════════════
   FAQ Chatbot — app.js
   NLP Pipeline: Stopword removal → Tokenization → TF-IDF → Cosine Similarity
   Features: Greeting, confidence threshold, follow-up suggestions, typing indicator
   ═══════════════════════════════════════════════════════════════ */

// ─── STOPWORDS ───
const STOPWORDS = new Set([
  "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
  "you", "your", "yours", "yourself", "yourselves",
  "he", "him", "his", "himself", "she", "her", "hers", "herself",
  "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
  "what", "which", "who", "whom", "this", "that", "these", "those",
  "am", "is", "are", "was", "were", "be", "been", "being",
  "have", "has", "had", "having", "do", "does", "did", "doing",
  "a", "an", "the", "and", "but", "if", "or", "because", "as",
  "until", "while", "of", "at", "by", "for", "with", "about",
  "against", "between", "through", "during", "before", "after",
  "above", "below", "to", "from", "up", "down", "in", "out",
  "on", "off", "over", "under", "again", "further", "then", "once",
  "here", "there", "when", "where", "why", "how", "all", "both",
  "each", "few", "more", "most", "other", "some", "such", "no",
  "nor", "not", "only", "own", "same", "so", "than", "too", "very",
  "s", "t", "can", "will", "just", "don", "should", "now",
  "would", "could", "might", "shall", "may", "please", "tell",
  "need", "want", "know", "get", "got", "also", "like"
]);

// ─── TEXT PREPROCESSING ───
function preprocess(text) {
  return text
    .toLowerCase()
    .replace(/[^\w\s]/g, "")   // remove punctuation
    .replace(/\d+/g, "")       // remove numbers
    .trim()
    .split(/\s+/)
    .filter(token => token.length > 1 && !STOPWORDS.has(token));
}

// ─── TERM FREQUENCY ───
function termFrequency(tokens) {
  const tf = {};
  tokens.forEach(t => { tf[t] = (tf[t] || 0) + 1; });
  // Normalize by doc length
  const len = tokens.length || 1;
  Object.keys(tf).forEach(t => { tf[t] /= len; });
  return tf;
}

// ─── INVERSE DOCUMENT FREQUENCY ───
function computeIDF(tfDocs) {
  const idf = {};
  const N = tfDocs.length;
  tfDocs.forEach(tf => {
    const seen = new Set();
    Object.keys(tf).forEach(term => {
      if (!seen.has(term)) {
        seen.add(term);
        idf[term] = (idf[term] || 0) + 1;
      }
    });
  });
  Object.keys(idf).forEach(term => {
    idf[term] = Math.log((N + 1) / (idf[term] + 1)) + 1; // smoothed IDF
  });
  return idf;
}

// ─── TF-IDF VECTOR ───
function tfidfVector(tf, idf) {
  const vec = {};
  Object.keys(tf).forEach(term => {
    vec[term] = tf[term] * (idf[term] || 0);
  });
  return vec;
}

// ─── COSINE SIMILARITY ───
function cosineSimilarity(vecA, vecB) {
  let dot = 0, magA = 0, magB = 0;
  const allTerms = new Set([...Object.keys(vecA), ...Object.keys(vecB)]);
  allTerms.forEach(term => {
    const a = vecA[term] || 0;
    const b = vecB[term] || 0;
    dot  += a * b;
    magA += a * a;
    magB += b * b;
  });
  if (magA === 0 || magB === 0) return 0;
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

// ─── GLOBAL STATE ───
let faqData   = null;   // raw JSON
let tfDocs    = [];     // TF maps for each FAQ question
let idf       = {};     // IDF map
let tfidfVecs = [];     // TF-IDF vectors for each FAQ question

const CONFIDENCE_THRESHOLD = 0.10;

// ─── GEMINI API CONFIG ───
// 🔑 Paste your Google Gemini API key below.
//    Get a free key at: https://aistudio.google.com/app/apikey
const GEMINI_API_KEY = "AIzaSyD09MMcqJ86dz8xzAe8SwvWhHuhuOJDZnY";
const GEMINI_MODEL   = "gemini-flash-latest";
const GEMINI_URL     = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent?key=${GEMINI_API_KEY}`;

// ─── LOAD & INDEX FAQ DATA ───
async function loadFAQs() {
  const resp = await fetch("faq_data.json");
  faqData = await resp.json();

  // Preprocess every FAQ question and build TF-IDF index
  tfDocs = faqData.faqs.map(entry => {
    const tokens = preprocess(entry.question);
    return termFrequency(tokens);
  });

  idf = computeIDF(tfDocs);
  tfidfVecs = tfDocs.map(tf => tfidfVector(tf, idf));
}

// ─── FIND BEST MATCH ───
function findBestMatch(query) {
  const queryTokens = preprocess(query);
  if (queryTokens.length === 0) {
    return { answer: null, score: 0, related: [], matchedQ: null };
  }

  const queryTF  = termFrequency(queryTokens);
  const queryVec = tfidfVector(queryTF, idf);

  let bestScore = -1;
  let bestIndex = -1;

  tfidfVecs.forEach((vec, idx) => {
    const score = cosineSimilarity(queryVec, vec);
    if (score > bestScore) {
      bestScore = score;
      bestIndex = idx;
    }
  });

  if (bestScore >= CONFIDENCE_THRESHOLD && bestIndex >= 0) {
    const faq = faqData.faqs[bestIndex];
    return {
      answer:   faq.answer,
      score:    bestScore,
      related:  faq.related || [],
      matchedQ: faq.question
    };
  }

  // Low confidence — suggest two random FAQ topics
  const shuffled = [...faqData.faqs].sort(() => 0.5 - Math.random());
  const suggestions = shuffled.slice(0, 2).map(f => f.question);
  return {
    answer:   null,
    score:    bestScore,
    related:  suggestions,
    matchedQ: null
  };
}

// ═══════════════════════════════════════════════════════════
//  GEMINI API — Fallback for any question
// ═══════════════════════════════════════════════════════════

async function askGemini(userQuery) {
  const systemPrompt =
    "You are a friendly, concise FAQ assistant for TechGadget products. " +
    "Answer the user's question helpfully in 2-3 sentences. " +
    "If the question is unrelated to tech products, still answer politely. " +
    "Always be conversational and helpful. Do not use markdown formatting (such as asterisks or bullet points) in your response; output plain text only.";

  const body = {
    contents: [
      {
        role: "user",
        parts: [{ text: userQuery }]
      }
    ],
    systemInstruction: {
      parts: [{ text: systemPrompt }]
    },
    generationConfig: {
      temperature: 0.7,
      maxOutputTokens: 2000
    }
  };

  try {
    const resp = await fetch(GEMINI_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });

    if (!resp.ok) {
      const errData = await resp.json().catch(() => ({}));
      console.error("Gemini API error:", resp.status, errData);
      return null;
    }

    const data = await resp.json();
    // Extract the text from the response
    const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
    return text || null;
  } catch (err) {
    console.error("Gemini fetch failed:", err);
    return null;
  }
}

// ═══════════════════════════════════════════════════════════
//  UI LOGIC
// ═══════════════════════════════════════════════════════════

const chatLog   = document.getElementById("chatLog");
const userInput = document.getElementById("userInput");
const sendBtn   = document.getElementById("sendBtn");

// ─── Add a message bubble to the chat ───
function addMessage(text, type) {
  const msg = document.createElement("div");
  msg.className = `message ${type}-message`;
  msg.textContent = text;
  chatLog.appendChild(msg);
  scrollToBottom();
}

// ─── Add bot message with optional typewriter effect ───
function addBotMessage(text, extraClass) {
  const msg = document.createElement("div");
  msg.className = `message bot-message${extraClass ? " " + extraClass : ""}`;
  chatLog.appendChild(msg);

  let i = 0;
  const speed = 12; // ms per character
  function type() {
    if (i < text.length) {
      msg.textContent += text.charAt(i);
      i++;
      scrollToBottom();
      setTimeout(type, speed);
    }
  }
  type();
  return msg;
}

// ─── Show follow-up suggestion chips ───
function addSuggestions(items) {
  if (!items || items.length === 0) return;

  const wrapper = document.createElement("div");
  wrapper.className = "suggestions";

  items.forEach(text => {
    const chip = document.createElement("button");
    chip.className = "suggestion-chip";
    chip.textContent = text;
    chip.addEventListener("click", () => {
      // Remove this suggestion row
      wrapper.remove();
      // Trigger the question
      userInput.value = text;
      handleSend();
    });
    wrapper.appendChild(chip);
  });

  chatLog.appendChild(wrapper);
  scrollToBottom();
}

// ─── Typing indicator ───
function showTyping() {
  const el = document.createElement("div");
  el.className = "typing-indicator";
  el.id = "typingBubble";
  el.innerHTML = "<span></span><span></span><span></span>";
  chatLog.appendChild(el);
  scrollToBottom();
}

function hideTyping() {
  const el = document.getElementById("typingBubble");
  if (el) el.remove();
}

function scrollToBottom() {
  chatLog.scrollTop = chatLog.scrollHeight;
}

// ─── Check if Gemini API key is configured ───
function isGeminiConfigured() {
  return GEMINI_API_KEY && GEMINI_API_KEY !== "YOUR_GEMINI_API_KEY_HERE";
}

// ─── Main send handler (async for Gemini calls) ───
async function handleSend() {
  const query = userInput.value.trim();
  if (!query || !faqData) return;

  // Show user bubble
  addMessage(query, "user");
  userInput.value = "";

  // Show typing indicator
  showTyping();

  // Step 1: Try FAQ matching first
  const result = findBestMatch(query);

  if (result.answer) {
    // ✅ High confidence FAQ match — show answer instantly
    hideTyping();
    addBotMessage(result.answer);
    setTimeout(() => addSuggestions(result.related), result.answer.length * 12 + 200);
    return;
  }

  // Step 2: Low confidence — call Gemini API for a smart answer
  if (isGeminiConfigured()) {
    try {
      const geminiAnswer = await askGemini(query);
      hideTyping();

      if (geminiAnswer) {
        // 🤖 Gemini answered successfully
        addBotMessage(geminiAnswer);
        // Suggest some FAQ topics the user might also be interested in
        const shuffled = [...faqData.faqs].sort(() => 0.5 - Math.random());
        const suggestions = shuffled.slice(0, 2).map(f => f.question);
        setTimeout(() => addSuggestions(suggestions), geminiAnswer.length * 12 + 200);
      } else {
        // Gemini returned empty — show fallback
        const fallback = "I couldn't find an answer right now. Try rephrasing your question!";
        addBotMessage(fallback, "low-confidence");
        setTimeout(() => addSuggestions(result.related), fallback.length * 12 + 200);
      }
    } catch {
      hideTyping();
      addBotMessage("Something went wrong. Please try again!", "low-confidence");
    }
  } else {
    // No API key configured — use offline fallback
    hideTyping();
    const fallback = "I'm not sure I have an answer for that. Could you rephrase your question?";
    addBotMessage(fallback, "low-confidence");
    if (result.related.length > 0) {
      setTimeout(() => addSuggestions(result.related), fallback.length * 12 + 200);
    }
  }
}

// ─── Event Listeners ───
sendBtn.addEventListener("click", handleSend);
userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") handleSend();
});

// ─── Intro Animation Timeline Coordinator ───
function runIntroAnimation() {
  const overlay = document.getElementById("intro-overlay");
  const chatContainer = document.getElementById("chatContainer");

  // Step 1: Start in walking state
  overlay.className = "intro-overlay state-walking";

  // Step 2: After walking completes (4s), place the suitcase
  setTimeout(() => {
    overlay.className = "intro-overlay state-placing";
  }, 4000);

  // Step 3: After placement completes (5.5s), open the suitcase
  setTimeout(() => {
    overlay.className = "intro-overlay state-opening";
  }, 5500);

  // Step 4: After latches open and glow starts (6.7s), emerge the chatbot
  setTimeout(() => {
    chatContainer.classList.remove("init-hidden");
    chatContainer.classList.add("emerge-active");
  }, 6700);

  // Step 5: After emerging starts to settle (7.9s), fade out the overlay
  setTimeout(() => {
    overlay.classList.add("fade-out");
  }, 7900);

  // Step 6: Complete intro sequence (8.7s), cleanup overlay and start chatbot greeting
  setTimeout(() => {
    overlay.style.display = "none";
    
    // Show greeting from faq_data.json
    addBotMessage(faqData.greeting || "👋 Hi! Ask me anything.");

    // Show initial suggestion chips after greeting finishes typing
    const greetLen = (faqData.greeting || "").length;
    setTimeout(() => {
      const starters = faqData.faqs.slice(0, 3).map(f => f.question);
      addSuggestions(starters);
    }, greetLen * 12 + 300);

    // Warn in console if Gemini is not configured
    if (!isGeminiConfigured()) {
      console.warn(
        "⚠️ Gemini API key not set. The chatbot will only answer FAQ-matched questions.\n" +
        "   Set your key in app.js → GEMINI_API_KEY to enable AI-powered answers for any question.\n" +
        "   Get a free key at: https://aistudio.google.com/app/apikey"
      );
    }
  }, 8700);
}

// ─── Bootstrap ───
loadFAQs().then(() => {
  runIntroAnimation();
});

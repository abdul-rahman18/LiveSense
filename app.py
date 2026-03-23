from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from transformers import BartForConditionalGeneration, BartTokenizer
import torch
import re

app = Flask(__name__)
CORS(app)

print("Loading BART model... (this may take a minute on first run)")
MODEL_NAME = "facebook/bart-large-cnn"
tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)
model = BartForConditionalGeneration.from_pretrained(MODEL_NAME)
model.eval()
print("Model loaded!")


def parse_messages(raw_text):
    messages = []
    for line in raw_text.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        if ':' in line:
            parts = line.split(':', 1)
            messages.append({"name": parts[0].strip(), "text": parts[1].strip()})
        else:
            messages.append({"name": "Student", "text": line})
    return messages


def sliding_window_chunks(messages, window_size=8, stride=4):
    chunks = []
    for i in range(0, len(messages), stride):
        chunk = messages[i:i + window_size]
        if len(chunk) >= 2:
            chunks.append(chunk)
    return chunks


def detect_sentiment(messages):
    positive_words = ['thank', 'great', 'amazing', 'excellent', 'clear', 'helpful',
                      'loved', 'enjoyed', 'wonderful', 'good', 'best', 'awesome']
    negative_words = ['confused', 'unclear', 'difficult', 'hard', 'lost',
                      'dont understand', "don't understand", 'problem', 'issue']
    pos = neg = neu = 0
    for m in messages:
        text = m['text'].lower()
        if any(w in text for w in positive_words):
            pos += 1
        elif any(w in text for w in negative_words):
            neg += 1
        else:
            neu += 1
    total = max(pos + neg + neu, 1)
    return {
        "positive": round(pos / total * 100),
        "neutral":  round(neu / total * 100),
        "negative": round(neg / total * 100)
    }


def extract_questions(messages):
    question_keywords = ['?', 'what', 'how', 'why', 'when', 'where',
                         'can you', 'will ', 'is the', 'are we', 'do we',
                         'should', 'could', 'would']
    return [m['text'] for m in messages
            if any(kw in m['text'].lower() for kw in question_keywords)]


def cluster_questions(questions):
    clusters = {
        "materials":  {"keywords": ["slide","link","book","reference","resource","share","upload","recording","portal","dataset"],
                       "label": "Will slides, recordings, and reference materials be shared?"},
        "project":    {"keywords": ["project","assignment","submission","deadline","individual","group","team"],
                       "label": "What are the project submission details and deadline?"},
        "library":    {"keywords": ["library","sklearn","python","software","tool","framework","allowed","use"],
                       "label": "Which Python libraries and tools are allowed?"},
        "evaluation": {"keywords": ["eval","metric","accuracy","grade","mark","assess","exam","test","score"],
                       "label": "How will we be evaluated — what metrics matter?"},
        "concept":    {"keywords": ["understand","explain","confused","difference","what is","how does","revisit","again"],
                       "label": "Can you re-explain the concepts covered today?"},
    }
    counts = {k: 0 for k in clusters}
    for q in questions:
        q_lower = q.lower()
        for key, val in clusters.items():
            if any(kw in q_lower for kw in val["keywords"]):
                counts[key] += 1
    trending = sorted(
        [{"question": clusters[k]["label"], "count": v} for k, v in counts.items() if v > 0],
        key=lambda x: -x["count"]
    )[:3]
    if not trending and questions:
        trending = [{"question": questions[0], "count": 1}]
    return trending


def summarize_with_bart(messages):
    combined = " ".join([f"{m['name']} said: {m['text']}" for m in messages])
    if len(combined.split()) < 30:
        return ["Not enough content to summarize — add more student messages."]
    inputs = tokenizer(combined, return_tensors="pt", max_length=1024, truncation=True)
    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            num_beams=4,
            max_length=120,
            min_length=40,
            length_penalty=2.0,
            early_stopping=True
        )
    raw = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    bullets = [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw) if s.strip()]
    return bullets[:4] if bullets else [raw]


def generate_action_items(messages):
    actions = []
    texts = " ".join([m['text'].lower() for m in messages])
    if any(w in texts for w in ['slide', 'share', 'link', 'recording', 'upload']):
        actions.append("Share session slides and recording on the portal")
    if any(w in texts for w in ['confused', 'understand', 'explain', 'revisit', 'unclear']):
        actions.append("Revisit confusing concepts in the next session")
    if any(w in texts for w in ['project', 'assignment', 'deadline', 'submission']):
        actions.append("Send a clear project brief with deadline and submission format")
    if any(w in texts for w in ['library', 'sklearn', 'software', 'tool', 'allowed']):
        actions.append("Clarify allowed tools and libraries for the project")
    if any(w in texts for w in ['book', 'reference', 'resource']):
        actions.append("Share a curated list of reference books and useful links")
    return actions[:3] if actions else ["Follow up with students on today's topics"]


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/summarize', methods=['POST'])
def summarize():
    data = request.json
    raw = data.get('chat', '')
    if not raw.strip():
        return jsonify({"error": "No chat provided"}), 400
    messages = parse_messages(raw)
    if len(messages) < 2:
        return jsonify({"error": "Need at least 2 messages"}), 400
    chunks = sliding_window_chunks(messages)
    last_chunk = chunks[-1] if chunks else messages
    live_summary       = summarize_with_bart(last_chunk)
    questions          = extract_questions(last_chunk)
    trending_questions = cluster_questions(questions)
    sentiment          = detect_sentiment(last_chunk)
    action_items       = generate_action_items(last_chunk)
    return jsonify({
        "live_summary":       live_summary,
        "trending_questions": trending_questions,
        "sentiment":          sentiment,
        "action_items":       action_items,
        "window_info": {
            "total_messages":      len(messages),
            "windows_processed":   len(chunks),
            "current_window_size": len(last_chunk)
        }
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)

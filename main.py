import os
import re
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

# تحميل المفتاح السري من ملف .env
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI(title="Fatin API")

# السماح لواجهة فاطمة بالاتصال بالخادم لاحقاً
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SYSTEM_PROMPT = """أنت محرك تحليل سلوكي لمنصة "فَطِن" للأطفال (7-10 سنوات).
حلّل النص العربي (فصحى أو لهجة) وأرجع النتيجة فقط بصيغة JSON:
- "safe": سليم أو توعوي/نقدي واضح.
- "guided": سلوك ضمني مثل إقصاء أو سخرية بحجة المزاح (أضف reflective_question).
- "restricted": تنمر صريح أو تشجيع على إيذاء (أضف explanation و parent_advice)."""

class TextRequest(BaseModel):
    text: str
    names: list[str] = []

def clean_and_anonymize(text: str, names_list: list[str]) -> str:
    text = re.sub(r'(\+?9665\d{8}|05\d{8})', '[رقم_محذوف]', text)
    for i, name in enumerate(names_list, start=1):
        if name.strip():
            text = text.replace(name, f'[الطفل_{i}]')
    return text.strip()

@app.get("/")
def home():
    return {"message": "أهلاً بك! خادم فَطِن شغّال ومربوط بـ Gemini API"}

@app.post("/analyze")
def analyze_text(req: TextRequest):
    safe_text = clean_and_anonymize(req.text, req.names)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=safe_text,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "classification": types.Schema(
                            type=types.Type.STRING,
                            enum=["safe", "guided", "restricted"],
                        ),
                        "reflective_question": types.Schema(type=types.Type.STRING),
                        "explanation": types.Schema(type=types.Type.STRING),
                        "parent_advice": types.Schema(type=types.Type.STRING),
                    },
                    required=["classification"],
                ),
        ),
    )

    return {
        "cleaned_text": safe_text,
        "result": json.loads(response.text),
    }
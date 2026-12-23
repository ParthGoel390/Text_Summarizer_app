from pathlib import Path
import re

import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer

app = FastAPI(
    title="Text Summarization App",
    description="A simple text summarization app using T5 model",
    version="1.0",
)

model_path = Path(__file__).parent / "saved_model"
model = T5ForConditionalGeneration.from_pretrained(model_path)
tokenizer = T5Tokenizer.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

templates = Jinja2Templates(directory=str(Path(__file__).parent))


class DialogueInput(BaseModel):
    dialogue: str


def clean_text(text: str) -> str:
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", "", text)
    return text.strip().lower()


def create_summary(dialogue: str) -> str:
    inputs = tokenizer(
        clean_text(dialogue),
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=128, num_beams=4)
    return tokenizer.decode(output[0], skip_special_tokens=True)


@app.post("/summarize")
async def summarize_text(item: DialogueInput):
    return {"summary": create_summary(item.dialogue)}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )
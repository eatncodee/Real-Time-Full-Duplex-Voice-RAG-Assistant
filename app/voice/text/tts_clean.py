"""Removes markdown, URLs and LaTeX that a TTS voice would read out literally."""

import re


def clean_text_for_tts(text):
    text = re.sub(r'\*+', '', text)      # Bold/Italic
    text = re.sub(r'_+', '', text)       # Underline/Italic
    text = re.sub(r'#+\s?', '', text)    # Headers
    text = re.sub(r'`+', '', text)       # Code blocks
    
    # 2. Remove List Markers (the starts of lines)
    text = re.sub(r'^\s*[-+*]\s+', '', text, flags=re.MULTILINE)
    # 3. 🟢 PROD ADDITION: Remove URLs (AI loves to yap links)
    text = re.sub(r'http[s]?://\S+', '', text)
    # 4. 🟢 PROD ADDITION: Remove LaTeX/Math symbols if they appear
    text = re.sub(r'\\\(|\\\)|\\\[|\\\]', '', text)
    # 5. Clean up whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

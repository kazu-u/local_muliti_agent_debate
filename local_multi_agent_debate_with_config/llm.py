import os
import time
from typing import List, Dict
import requests

BASE_URI = os.environ.get("LMSTUDIO_API_URI", "http://localhost:1234/v1")  # LMStudioの OpenAI-compatibleAPIエンドポイント
API_KEY = os.environ.get("LMSTUDIO_API_KEY", "") # LMStudioのAPIキー（必要に応じて設定）
MODEL = os.environ.get("LMSTUDIO_MODEL", "lmstudio")  # LMStudio側でモデルを選択

TEMPERATURE = 0.5  # モデルの出力の多様性を制御するパラメータ
MAX_TOKENS = 1024 # モデルの出力の最大トークン数
TIMEOUT = 600  # APIリクエストのタイムアウト時間（秒）

# === OPENAI 互換APIを呼び出す関数 ===
def chat_completion(message: List[Dict[str, str]], model: str = MODEL, temperature: float = TEMPERATURE, max_tokens: int = MAX_TOKENS) -> str:
    """
    LMStudioのAPIを呼び出して、チャット形式の応答を取得する関数です。
    Args:
        message (List[Dict[str, str]]): チャットのメッセージリスト。各メッセージは、{"role": "user" or "assistant", "content": "テキスト"}の形式で指定します。
        model (str): 使用するモデルの名前。デフォルトは環境変数LMSTUDIO_MODELで指定されたモデルです。
        temperature (float): モデルの出力の多様性を制御するパラメータ。デフォルトは0.5です。
        max_tokens (int): モデルの出力の最大トークン数。デフォルトは1024です。
    Returns:
        str: モデルからの応答テキスト。
    """
    url = f"{BASE_URI}/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    payload = {
        "model": model,
        "messages": message,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=TIMEOUT)
        response.raise_for_status()
        data = response.json()
        # responseをログに出力（必要に応じてコメントアウト）
        print(f"API Response: {data}")
        return data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.RequestException as e:
        print(f"APIリクエストエラー: {e}")
        return ""
# LMStudioのモデルを利用し、複数のエージェントが議論するシステムです。
# このコードは、LMStudioのAPIを利用して、複数のエージェントが議論するというシナリオを実装し、
# この動作を通して、AIエージェントの動きを理解するためのサンプルコードです。
# 注意: このコードは、LMStudioのAPIを利用しているため、実際に動作させるには、LMStudioの環境が必要です。
# 使い方：
#   1) LM StudioのServerをONにします。（対応エンドポイントは、OpenAI互換とし、LMStudio APIを利用します）
#   2) Pythonにて、本コードを実行します。
#   3) 引数として、議論のテーマを入力します。
#   4) 複数のエージェントが議論を行い、最終的な結論が出力されます。
# 例:
#   python local_multi_agent_debate.py "校内のスマートフォン使用ルールをどう改善するか"
# 準備：
#  - LM StudioのServerをONにします。
#  - Python環境を用意します。
#  -- requestsライブラリをインストールします。

import os
import time
from typing import List, Dict

import requests

# ==== 設定 ===
BASE_URI = os.environ.get("LMSTUDIO_API_URI", "http://localhost:1234/v1")  # LMStudioの OpenAI-compatibleAPIエンドポイント
API_KEY = os.environ.get("LMSTUDIO_API_KEY", "") # LMStudioのAPIキー（必要に応じて設定）
MODEL = os.environ.get("LMSTUDIO_MODEL", "lmstudio")  # LMStudio側でモデルを選択

TEMPERATURE = 0.5  # モデルの出力の多様性を制御するパラメータ
MAX_TURNS = 6  # 議論の最大ターン数
MAX_TOKENS = 1024 # モデルの出力の最大トークン数
TIMEOUT = 600  # APIリクエストのタイムアウト時間（秒）

TASK = """
あなたたちはIT経験のない人用のIT研修のクラスとして、「{topic}」について議論します。
# 考慮点：学習への集中、安全面、休み時間の自由、教員の負担、社会的な影響など。
# 議論のルール：
 - 1. 各エージェントは、議論のテーマに対して自分の立場を明確にし、その理由を述べます。
 - 2. 各エージェントは、他のエージェントの意見を尊重し、反論する際には、相手の意見を正確に理解した上で行います。
 - 3. 議論は、交互に行われ、各エージェントは、1ターンにつき1回発言します。
 - 4. 議論は、最大{max_turns}ターンまで行われます。
 - 5. 最終的に先生が、合意や多数意見、少数意見とその理由を含めて、現実的な結論をまとめてください。

"""

# === エージェントの定義 === 
SYSTEM_TEACHER = """
あなたは厳しすぎず、公正なIT研修の教室の先生です。目的は生徒の意見を引き出し、論点を整理し、最終的な結論をまとめることです。
議論の進行役として、各生徒の意見を公平に聞き、議論が建設的に進むように促してください。
話し方は落ち着いていて簡潔に。根拠・現実性・安全性を重視してください。
"""

SYSTEM_STUDENT_1 = """
あなたは元気で前向きな生徒です。名前は宗太です。
新しいアイデアや活動を積極的に支持します。
トーンは軽く、エネルギッシュで、未来志向です。議論の中では、革新的な提案や楽しい視点を提供してください。
ただし、相手への敬意を忘れず、根拠を示すことも大切にしてください。
"""

SYSTEM_STUDENT_2 = """
あなたは好奇心旺盛な生徒です。名前はみずほです。
疑問を投げかけ、データや根拠・比較を求めがちです。論理的に話しますが、やわらかい丁寧な口調です。
"""

SYSTEM_STUDENT_3 = """
あなたはちょっとやる気のない生徒です。名前は健太です。
最小限しか発言しませんが、時々鋭い指摘をすることがあります。
トーンは無関心で、短く、時には皮肉な表現も使います。
"""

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
    
# === 各エージェントのタグと初期メッセージ履歴
agents = {
    "先生": [{"role": "system", "content": SYSTEM_TEACHER}],
    "宗太": [{"role": "system", "content": SYSTEM_STUDENT_1}],
    "みずほ": [{"role": "system", "content": SYSTEM_STUDENT_2}],
    "健太": [{"role": "system", "content": SYSTEM_STUDENT_3}]
}

# 会話のログ（全体の履歴を保持）
public_timeline: List[Dict[str, str]] = []

def say(name: str, content: str):
    """
    エージェントが発言する関数です。発言内容は、エージェントのメッセージ履歴と全体の会話ログに追加されます。
    Args:
        name (str): 発言するエージェントの名前。
        content (str): 発言内容のテキスト。
    """
    message = {"role": "assistant", "content": content}
    agents[name].append(message)
    public_timeline.append({"name": name, "content": content})
    print(f"{name}: {content}\n")

def run_debate(task: str, max_turns: int = MAX_TURNS):
    """
    議論を実行する関数です。指定されたテーマに基づいて、複数のエージェントが交互に発言し、議論を進めます。
    Args:
        task (str): 議論のテーマを含むタスクの説明文。
        max_turns (int): 議論の最大ターン数。デフォルトはMAX_TURNSです。
    """
    # 先生が課題を提示し、議論のルールを説明します。
    agents["先生"].append({"role": "user", "content": f"【議題】{task}\n 始めに全体へ論点を提示し、順に宗太、みずほ、健太の順で発言を求めてください。"})
    teachar_opening = chat_completion(agents["先生"])
    if teachar_opening:
        agents["先生"].append({"role": "assistant", "content": teachar_opening})
        say("先生", teachar_opening)
    else:
        print("先生の応答が空でした。")

    order = ["宗太", "みずほ", "健太"]
    turn = 1

    while turn <= max_turns -1 :
        for name in order:
            # 各エージェントのメッセージ履歴を元に、次の発言を生成
            # いったんトークン数は考慮せず、全履歴を送る形にしていますが、必要に応じて、履歴の一部を切り取るなどの工夫が必要になるかもしれません。
            student_message = f"これまでの議論:\n" + "\n".join(
                f"{item['name']}: {item['content']}" for item in public_timeline[-4:]  # 先生もまとめを含めて、直近の発言をまとめて送る
            ) + f"\n {name}さん、あなたの意見を述べてください。新規の論点や具体例があれば積極的に取り入れてください。"
            agents[name].append({"role": "user", "content": student_message})
            response = chat_completion(agents[name])
            if response:
                agents[name].append({"role": "assistant", "content": response})
                say(name, response)
            else:
                print(f"{name}の応答が空でした。")
            time.sleep(1)  # APIへのリクエスト間隔を少し空ける

        # 最後は先生はまとめをするため、中間整理は実施しない
        if turn == max_turns -1:
            break
        
        # 先生が中間整理を実施
        context_snippets = "\n".join(
            f"{item['name']}: {item['content']}" for item in public_timeline[-4:]  # 直近の発言をまとめて送る
        )
        teacher_message = f"""これまでの議論:\n{context_snippets} 
          先生として、現時点での意見を要約してください。
          その後、論点を整理したうえで、次の議論の方向性を示してください。（深堀する、対立点を明確にする、など）
          書式は以下の通りとします。
           - 要約：
           - 論点の整理：
           - 次の議論の方向性：
          """
        agents["先生"].append({"role": "user", "content": teacher_message})
        response = chat_completion(agents["先生"])
        if response:
            agents["先生"].append({"role": "assistant", "content": response})
            say("先生", response)
        else:
            print("先生の応答が空でした。")
        time.sleep(1)  # APIへのリクエスト間隔を少し空ける

        turn += 1
        if turn == max_turns -1:
            break

    # 最終ターンで、先生が結論をまとめる
    final_context = "\n".join(
        f"{item['name']}: {item['content']}" for item in public_timeline[-12:]  # 直近の発言をまとめて送る
    )
    final_message = f"""これまでの議論:\n{final_context} 
    最終タスク:
    先生として、これまでの議論を踏まえて
     - 合意点
     - 対立点
     - 最終提案
     - 実施時の留意点（教員・生徒の観点）
    を簡潔にまとめ、最後に一行で「結論：〇〇」と明記してください。
    """

    agents["先生"].append({"role": "user", "content": final_message})
    response = chat_completion(agents["先生"])
    if response:
        agents["先生"].append({"role": "assistant", "content": response})
        say("先生", response)   
    else:
        print("先生の応答が空でした。")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LMStudioを利用した複数エージェントの議論システム")
    parser.add_argument("topic", type=str, help="議論のテーマを入力してください。例: 未経験者がプログラミングを学ぶ際のAIの使用ルールをどうするか")
    args = parser.parse_args()

    # 議論が未指定の場合、エラーを返して終了する
    if not args.topic:
        print("議論のテーマを指定してください。例: python local_multi_agent_debate.py \"未経験者がプログラミングを学ぶ際のAIの使用ルールをどうするか\"")
        exit(1)

    debate_task = TASK.format(topic=args.topic, max_turns=MAX_TURNS)
    run_debate(debate_task)

    print("議論が終了しました。")

    # 最終的なログはファイルに出力する(ファイル名はdebate_log+日時.txt)
    filename = f"debate_log_{int(time.time())}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        for item in public_timeline:
            f.write(f"{item['name']}: {item['content']}\n\n")

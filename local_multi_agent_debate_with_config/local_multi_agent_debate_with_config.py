# LMStudioのモデルを利用し、複数のエージェントが議論するシステムです。
# このコードは、LMStudioのAPIを利用して、複数のエージェントが議論するというシナリオを実装し、
# この動作を通して、AIエージェントの動きを理解するためのサンプルコードです。
# 注意: このコードは、LMStudioのAPIを利用しているため、実際に動作させるには、LMStudioの環境が必要です。
# 使い方：
#   1) LM StudioのServerをONにします。（対応エンドポイントは、OpenAI互換とし、LMStudio APIを利用します）
#   2) エージェントの設定を、jsonファイルで管理します。ファイル名は agents_config.jsonとします。ファイルの内容は以下の例を参考にしてください。
#   例: agents_config.json
#   {
#       "task": "あなたたちはIT経験のない人用のIT研修のクラスとして、「{topic}」について議論します。
#           考慮点：学習への集中、安全面、休み時間の自由、教員の負担、社会的な影響など。
#           議論のルール：
#               1. 各エージェントは、議論のテーマに対して自分の立場を明確にし、その理由を述べます。
#               2. 各エージェントは、他のエージェントの意見を尊重し、反論する際には、相手の意見を正確に理解した上で行います。
#               3. 議論は、交互に行われ、各エージェントは、1ターンにつき1回発言します。
#               4. 議論は、最大{max_turns}ターンまで行われます。
#               5. 最終的に先生が、合意や多数意見、少数意見とその理由を含めて、現実的な結論をまとめてください。",
#       "moderator": {
#           "index": 0,
#           "name": "ミナト",
#           "position": "先生",
#           "system": "あなたは厳しすぎず、公正なIT研修の教室の先生です。目的は生徒の意見を引き出し、論点を整理し、最終的な結論をまとめることです。議論の進行役として、各生徒の意見を公平に聞き、議論が建設的に進むように促してください。話し方は落ち着いていて簡潔に。根拠・現実性・安全性を重視してください。"
#       },
#       "participants": [{
#          "participant1": {
#              "index": 1,
#              "name": "宗太",
#              "position": "生徒",
#              "system": "あなたは元気で前向きな生徒です。名前は宗太です。新しいアイデアや活動を積極的に支持します。トーンは軽く、エネルギッシュで、未来志向です。議論の中では、革新的な提案や楽しい視点を提供してください。ただし、相手への敬意を忘れず、根拠を示すことも大切にしてください。"
#          },
#           "participant2": {
#              "index": 2,
#              "name": "みずほ",
#              "position": "生徒",
#              "system": "あなたは好奇心旺盛な生徒です。名前はみずほです。疑問を投げかけ、データや根拠・比較を求めがちです。論理的に話しますが、やわらかい丁寧な口調です。"
#          },  
#           "participant3": {
#              "index": 3,
#              "name": "健太",
#              "position": "生徒",
#              "system": "あなたはちょっとやる気のない生徒です。名前は健太です。最小限しか発言しませんが、時々鋭い指摘をすることがあります。トーンは無関心で、短く、時には皮肉な表現も使います。"
#          }
#        }]
#   }
#   3) Pythonにて、本コードを実行します。
#   4) 引数として、議論のテーマを入力します。
#   5) 複数のエージェントが議論を行い、最終的な結論が出力されます。
# 例:
#   python local_multi_agent_debate_with_file.py "校内のスマートフォン使用ルールをどう改善するか"
# 準備：
#  - LM StudioのServerをONにします。
#  - Python環境を用意します。
#  - エージェントの設定ファイル（agents_config.json）を作成します。
#  - requestsライブラリをインストールします。
#  - jsonライブラリをインストールします（通常はPythonに標準で含まれています）。

import os
import time
import json
import argparse
from llm import chat_completion
from typing import List, Dict

# ==== 設定 ===

# エージェント設定ファイル名
AGENT_CONFIG_FILE = "agents_config.json"

class DebateManager:

    # 議論の最大ターン数
    MAX_TURNS = 6  

    '''
    複数エージェントの議論を管理するクラスです。エージェントの設定の読み込み、議論の進行、発言の管理などを担当します。
    '''
    def __init__(self):
        # 各エージェントのメッセージ履歴を保持する辞書
        self.agents = {}
        # 会話のログ（全体の履歴を保持）
        self.public_timeline: List[Dict[str, str]] = []
        # 議論のテーマを含むタスクの説明文
        self.task = ""
        # モデレーターの設定（名前、役割、システムプロンプトなど）
        self.moderator = {}
        # 参加者の設定（名前、役割、システムプロンプトなど）
        self.participants = []
    
    def load_agent_config(self, file_path: str) :
        """
        エージェントの設定をJSONファイルから読み込む関数
        Args:
            file_path (str): エージェントの設定が記載されたJSONファイルのパス。
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                config = json.load(f)
                self.task = config.get("task", "")
                self.moderator = config.get("moderator", {})
                self.participants = config.get("participants", [])
                # 簡易チェック
                if not self.task:
                    print("エージェント設定ファイルに議論のテーマが記載されていません。")
                    exit(1)
                if not self.moderator:
                    print("エージェント設定ファイルにモデレーターの設定が記載されていません。")
                    exit(1) 
                if not self.participants:
                    print("エージェント設定ファイルに参加者の設定が記載されていません。")
                    exit(1)
        except FileNotFoundError:
            print(f"エージェント設定ファイルが見つかりません: {file_path}")
            exit(1)
        except json.JSONDecodeError as e:
            print(f"エージェント設定ファイルのJSON形式エラー: {e}")
            exit(1)
    
    def setup_agents(self):
        """
        エージェントの設定を元に、各エージェントのメッセージ履歴を初期化する関数です。
        """
        self.agents = {}

        # モデレーターをエージェントに追加
        self.agents[self.moderator["index"]] = [{"role": "system", "content": self.moderator["system"]}]
        # 参加者をエージェントに追加
        for participant in self.participants:
            for key, value in participant.items():
                self.agents[value["index"]] = [{"role": "system", "content": value["system"]}]

    def say(self,index: int,name: str, position: str, content: str):
        """
        エージェントが発言する関数。発言内容は、エージェントのメッセージ履歴と全体の会話ログに追加。
        Args:
            index (int): 発言するエージェントのインデックス
            name (str): 発言するエージェントの名前。
            position (str): 発言するエージェントの役割（例: 先生、生徒など）
            content (str): 発言内容のテキスト。
        """
        message = {"role": "assistant", "content": content}
        self.agents[index].append(message)
        self.public_timeline.append({"name": name, "position": position, "content": content})
        print(f"{name} ({position}): {content}\n")

    def run_debate(self, topic:str):
        """
        議論を実行する関数です。指定されたテーマに基づいて、複数のエージェントが交互に発言し、議論を進めます。
        Args:
            topic (str): 議論のテーマを含むタスクの説明文。
        """
        # moderatorが課題を提示し、議論のルールを説明
        self.agents[self.moderator["index"]].append({"role": "user", "content": self.task.format(topic=topic, max_turns=self.MAX_TURNS)})
        moderator_opening = chat_completion(self.agents[self.moderator["index"]])
        if moderator_opening:
            self.agents[self.moderator["index"]].append({"role": "assistant", "content": moderator_opening})
            self.say(self.moderator["index"], self.moderator["name"], self.moderator["position"], moderator_opening)
        else:
            print(f"{self.moderator['name']}({self.moderator['position']})の応答が空でした。")

        # 参加者の順番を決定
        all_participants = []
        for participant in self.participants:
            for key, value in participant.items():
                all_participants.append(value)
        all_participants.sort(key=lambda x: x["index"])  # インデックス順にソート
        turn = 1

        while turn <= self.MAX_TURNS :

            for participant in all_participants:
                # 各エージェントのメッセージ履歴を元に、次の発言を生成
                participant_message = f"これまでの議論:\n" + "\n".join(
                    f"{item['name']}: {item['content']}" for item in self.public_timeline[-(len(all_participants)):]  # moderatorのまとめを含めて、直近の発言をまとめて送る
                ) + f"\n {participant['name']}さん、あなたの意見を述べてください。新規の論点や具体例があれば積極的に取り入れてください。"
                self.agents[participant["index"]].append({"role": "user", "content": participant_message})
                response = chat_completion(self.agents[participant["index"]])
                if response:
                    self.say(participant["index"], participant["name"], participant["position"], response)
                else:
                    print(f"{participant['name']}({participant['position']})の応答が空でした。")

                time.sleep(1)  # APIへのリクエスト間隔を少し空ける

            # 最後はmoderatorがまとめをするため、中間整理は実施しない
            if turn == self.MAX_TURNS :
                break
            
            # モデレーターが中間整理を実施
            context_snippets = "\n".join(
                f"{item['name']}: {item['content']}" for item in self.public_timeline[-(len(all_participants)+1):]  # moderatorのまとめを含めて、直近の発言をまとめて送る
            )
            moderator_message = f"""これまでの議論:\n{context_snippets} 
                モデレーターとして、現時点での意見を要約してください。
                その後、論点を整理したうえで、次の議論の方向性を示してください。（深堀する、対立点を明確にする、など）
                ただし、もともとのテーマ「{topic}」から逸脱している場合は、議論をテーマに引き戻すようにしてください。
                書式は以下の通りとします。
                - 要約：
                - 論点の整理：
                - 次の議論の方向性：
                """

            self.agents[self.moderator["index"]].append({"role": "user", "content": moderator_message})
            response = chat_completion(self.agents[self.moderator["index"]])
            if response:
                self.say(self.moderator["index"], self.moderator["name"], self.moderator["position"], response)
            else:
                print(f"{self.moderator['name']}({self.moderator['position']})の応答が空でした。")
            time.sleep(1)  # APIへのリクエスト間隔を少し空ける

            turn += 1

        # 最後に、モデレーターが結論をまとめる
        final_context = "\n".join(
            f"{item['name']}: {item['content']}" for item in self.public_timeline[-(len(all_participants)+1)*3:]  
        )
        final_message = f"""これまでの議論:\n{final_context} 
        最終タスク:
        モデレーターとして、これまでの議論を踏まえて
        - 合意点
        - 対立点
        - 最終提案
        - 実施時の留意点（モデレーター・参加者の観点）
        を簡潔にまとめ、最後に一行で「結論：〇〇」と明記してください。
        """

        self.agents[self.moderator["index"]].append({"role": "user", "content": final_message})
        response = chat_completion(self.agents[self.moderator["index"]])
        if response:
            self.say(self.moderator["index"], self.moderator["name"], self.moderator["position"], response)
        else:
            print(f"{self.moderator['name']}({self.moderator['position']})の応答が空でした。")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="LMStudioを利用した複数エージェントの議論システム")
    parser.add_argument("topic", type=str, help="議論のテーマを入力してください。例: 未経験者がプログラミングを学ぶ際のAIの使用ルールをどうするか")
    args = parser.parse_args()

    # 議論が未指定の場合、エラーを返して終了する
    if not args.topic:
        print("議論のテーマを指定してください。例: python local_multi_agent_debate_with_config.py \"未経験者がプログラミングを学ぶ際のAIの使用ルールをどうするか\"")
        exit(1)
    
    # エージェント管理クラスを初期化し、設定ファイルを読み込む
    manager = DebateManager()
    manager.load_agent_config(AGENT_CONFIG_FILE)
    manager.setup_agents()

    manager.run_debate(args.topic)

    print("議論が終了しました。")

    # 最終的なログはファイルに出力する(ファイル名はdebate_log+日時.txt)
    filename = f"debate_log_{int(time.time())}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        for item in manager.public_timeline:
            f.write(f"{item['name']}({item['position']}): {item['content']}\n\n")

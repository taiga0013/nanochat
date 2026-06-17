# アーキテクチャ

## 構成

### `nanochat/` — コアライブラリ

各ファイルの役割を表形式でまとめる：

| ファイル | 役割 |
|---|---|
| `gpt.py` | GPTモデル本体。`GPTConfig`・`GPT`・`CausalSelfAttention`・`MLP`・`Block` を定義。RoPE、GQA、スライディングウィンドウアテンション、Value Embedding (ResFormer) など最新の改良を含む |
| `engine.py` | 推論エンジン。`KVCache` によるキャッシュ管理、バッチ生成、Python ツール呼び出し（電卓機能）のステートマシンを実装 |
| `dataloader.py` | 事前学習用の分散データローダー。BOS-aligned Best-Fit パッキングで 100% トークン利用率を実現 |
| `dataset.py` | 事前学習データセット（ClimbMix-400B）の管理。Parquet ファイルのダウンロード・イテレーション |
| `common.py` | 共通ユーティリティ。デバイス自動検出、DDP 初期化・クリーンアップ、`COMPUTE_DTYPE` 自動判定、GPU ピーク FLOPS テーブル |
| `checkpoint_manager.py` | チェックポイントの保存・読み込み。`base` / `sft` / `rl` の 3 フェーズに対応した `load_model` 関数を提供 |
| `core_eval.py` | CORE ベンチマーク評価のコアロジック。多肢選択・スキーマ・言語モデリングの 3 タスクタイプに対応 |
| `execution.py` | LLM が生成した Python コードのサンドボックス実行。タイムアウト・メモリ制限・危険関数の無効化を実装 |
| `flash_attention.py` | Flash Attention 3 (Hopper GPU) と PyTorch SDPA の統合インターフェース。ハードウェアに応じて自動切り替え |
| `fp8.py` | FP8 学習の実装。`Float8Linear` で `nn.Linear` をドロップイン置換 |
| `loss_eval.py` | Bits per Byte (BPB) 評価。語彙サイズに依存しない損失指標を計算 |
| `optim.py` | `MuonAdamW` / `DistMuonAdamW` 最適化器。行列パラメータに Muon、埋め込み等に AdamW を使い分ける混合最適化器 |
| `report.py` | 学習レポートの生成・管理。各フェーズの結果を Markdown ファイルに記録し最終レポートに集約 |
| `tokenizer.py` | BPE トークナイザー。`HuggingFaceTokenizer` と `RustBPETokenizer`（rustbpe + tiktoken）の 2 実装。会話フォーマットのレンダリング (`render_conversation`) も担当 |
| `ui.html` | Web チャット UI の HTML ファイル |

### `scripts/` — 実行スクリプト群

各学習・評価・推論フェーズのエントリーポイント。`python -m scripts.XXX` で直接実行する。

| ファイル | 役割 |
|---|---|
| `tok_train.py` | トークナイザーの学習 |
| `tok_eval.py` | トークナイザーの評価（GPT-2・GPT-4 との圧縮率比較） |
| `base_train.py` | ベースモデルの事前学習 |
| `base_eval.py` | ベースモデルの評価（CORE・BPB・サンプリング） |
| `chat_sft.py` | チャットモデルの Supervised Fine-Tuning (SFT) |
| `chat_rl.py` | チャットモデルの強化学習（GRPO/REINFORCE） |
| `chat_eval.py` | チャットモデルの評価（ChatCORE メトリクス） |
| `chat_cli.py` | CLI チャットインターフェース |
| `chat_web.py` | Web チャットサーバー（FastAPI、マルチ GPU 対応） |

学習フローの全体像：

```mermaid
graph LR
  tok_train --> base_train
  base_train --> chat_sft
  chat_sft --> chat_rl
  tok_train --> tok_eval
  base_train --> base_eval
  chat_sft --> chat_eval
  chat_rl --> chat_eval
  chat_eval --> chat_cli
  chat_eval --> chat_web
```

### `tasks/` — タスク定義

評価・SFT 学習に使うデータセットのラッパー群。全タスクは `tasks/common.py` の `Task` 基底クラスを継承し、`get_example(index)` で会話形式のデータを返す統一インターフェースを持つ。

| ファイル | 役割 | eval_type |
|---|---|---|
| `common.py` | `Task` 基底クラス、`TaskMixture`、`TaskSequence`、`render_mc` | — |
| `arc.py` | ARC-Easy / ARC-Challenge（理科推論） | categorical |
| `mmlu.py` | MMLU（57 分野の多肢選択） | categorical |
| `gsm8k.py` | GSM8K（小学校数学）。RL 用 `reward()` も実装 | generative |
| `humaneval.py` | HumanEval（コーディング）。サンドボックス実行でテスト検証 | generative |
| `smoltalk.py` | SmolTalk（汎用会話、46 万行）。SFT の主要データソース | — (SFT用) |
| `spellingbee.py` | SpellingBee（文字カウント）と SimpleSpelling（スペリング）。Python ツール呼び出しを含む合成データ | generative |
| `customjson.py` | JSONL ファイルから会話を読み込む汎用ローダー | — (SFT用) |

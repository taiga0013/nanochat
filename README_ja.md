# nanochat

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochatは、LLMの学習を行うための最もシンプルな実験用ハーネスです。単一GPUノード上で動作するよう設計されており、コードは最小限でハック可能、そしてトークン化・事前学習・ファインチューニング・評価・推論・チャットUIなど、LLMの主要なステージをすべてカバーしています。例えば、2019年には約43,000ドルかかったGPT-2相当のLLMを、わずか48ドル（8XH100 GPUノードで約2時間）で自分自身で学習し、おなじみのChatGPT風WebUIで会話することができます。スポットインスタンスを利用すれば、総コストは約15ドルまで下がります。より一般的には、nanochatは`--depth`（GPTトランスフォーマーモデルのレイヤー数）という単一の複雑さダイヤルを設定するだけで、計算最適なモデルのミニシリーズ全体をそのまま学習できるよう構成されています（GPT-2相当の能力はおおよそdepth 26に相当します）。その他のハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、weight decay等）はすべて最適な形で自動的に計算されます。

リポジトリに関する質問は、Devin/Cognitionの[DeepWiki](https://deepwiki.com/karpathy/nanochat)を使って質問するか、[Discussionsタブ](https://github.com/karpathy/nanochat/discussions)を利用するか、Discordの[#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031)チャンネルにお越しください。

## Time-to-GPT-2 リーダーボード

現在、開発の主な焦点は事前学習ステージのチューニングにあります。これは最も多くの計算リソースを消費するステージです。modded-nanogptリポジトリに触発され、進捗とコミュニティの協力を促進するため、nanochatは「GPT-2スピードラン」のリーダーボードを維持しています。これは、DCLM COREスコアで測定されるGPT-2グレードの能力に到達するまでに必要な実時間（ウォールクロック時間）です。[runs/speedrun.sh](runs/speedrun.sh)スクリプトは、GPT-2グレードのモデルを学習して会話するためのリファレンス手順を常に反映しています。現在のリーダーボードは以下の通りです：

| # | time | val_bpb | CORE | 説明 | 日付 | コミット | 貢献者 |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168 hours | - | 0.2565 | OpenAI GPT-2 オリジナルチェックポイント | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24 ベースライン、やや過学習 | Jan 29 2026 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26 やや学習不足 **+fp8** | Feb 2 2026 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | 総バッチサイズを100万トークンに拡大 | Feb 5 2026 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | データセットをNVIDIA ClimbMixに変更 | Mar 4 2026 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [ラウンド1](https://x.com/karpathy/status/2031135152349524125) | Mar 9 2026 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearch ラウンド2 | Mar 14 2026 | a825e63 | @karpathy |

主要な指標は「Time to GPT-2」— 8XH100 GPUノードでGPT-2（1.6B）のCOREスコアを上回るために必要なウォールクロック時間です。GPT-2のCOREスコアは0.256525です。2019年にはGPT-2の学習に約43,000ドルかかりましたが、7年間にわたるスタック全体の多くの進歩により、現在ではこれをはるかに速く、100ドル未満で実現できるようになりました（例：現在の約3ドル/GPU/時間で、8XH100ノードは約24ドル/時間、つまり2時間で約48ドル）。

リーダーボードの解釈方法と貢献方法の詳細は、[dev/LEADERBOARD.md](dev/LEADERBOARD.md)をご覧ください。

## はじめに

### セットアップ

nanochatは依存関係管理に[uv](https://docs.astral.sh/uv/)を使用しています。インストール方法：

```bash
uv sync --extra gpu    # CUDA（A100/H100等）向け
uv sync --extra cpu    # （または）CPU専用 / MPS向け
source .venv/bin/activate
```

開発用（pytest、matplotlib、ipykernel、transformers等が追加されます）：

```bash
uv sync --extra gpu --group dev
```

### GPT-2の再現と会話

最も楽しいのは、自分自身のGPT-2を学習して会話することです。そのためのパイプライン全体が[runs/speedrun.sh](runs/speedrun.sh)という単一のファイルに含まれており、8XH100 GPUノード上で実行するよう設計されています。お好みのプロバイダー（例：私は[Lambda](https://lambda.ai/service/gpu-cloud)を使っており、気に入っています）から新しい8XH100 GPUボックスを起動し、学習スクリプトを実行してください：

```bash
bash runs/speedrun.sh
```

実行には約3時間かかるため、screenセッション内で実行することをお勧めします。完了したら、ChatGPT風のWeb UIで会話できます。ローカルのuv仮想環境がアクティブであることを再度確認し（`source .venv/bin/activate`を実行）、サーバーを起動してください：

```bash
python -m scripts.chat_web
```

表示されたURLにアクセスしてください。正しくアクセスするよう注意してください。例えばLambdaの場合、使用しているノードのパブリックIPの後にポートを付けます（例：[http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/)）。あとは、ChatGPTに話すように自分のLLMと会話しましょう！物語や詩を書かせてみてください。自分が誰かを聞いてハルシネーションを見てみてください。空がなぜ青いか聞いてみてください。あるいはなぜ緑なのか。このスピードランは4e19 FLOPsの能力モデルなので、幼稚園児と話しているような感覚です :)

---

<img width="2672" height="1520" alt="image" src="https://github.com/user-attachments/assets/ed39ddf8-2370-437a-bedc-0f39781e76b5" />

---

その他の注意事項：

- コードはAmpere 8XA100 GPUノードでも問題なく動作しますが、やや遅くなります。
- `torchrun`を省略すれば、単一GPUでもすべてのコードが問題なく動作し、ほぼ同一の結果が得られます（コードは自動的に勾配累積に切り替わります）。ただし、8倍の時間がかかります。
- GPU(s)のVRAMが80GB未満の場合、ハイパーパラメータを調整しないとOOM（メモリ不足）になります。スクリプト内の`--device-batch-size`を探し、収まるまで値を小さくしてください（例：デフォルトの32から16、8、4、2、あるいは1へ）。それ以下の場合は、もう少し知識が必要で、工夫する必要があります。
- コードの大部分は標準的なPyTorchなので、xpu、mps等、PyTorchをサポートするあらゆる環境で動作するはずですが、すべてのコードパスを個人的にテストしたわけではないため、問題が生じる可能性があります。

## 研究

研究者としてnanochatの改善に貢献したい場合、[runs/scaling_laws.sh](runs/scaling_laws.sh)と[runs/miniseries.sh](runs/miniseries.sh)の2つのスクリプトが参考になります。関連ドキュメントは[Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420)をご覧ください。素早い実験（約5分の事前学習）には、12層モデル（GPT-1相当のサイズ）を学習するのがお気に入りのスケールです。例えば：

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

これはwandb（実行名 "d12"）を使用し、COREメトリクスは最終ステップでのみ実行され、中間チェックポイントのサンプリングと保存は行いません。コードを変更してd12（またはd16等）を再実行し、改善されたかどうかを確認する反復ループで使っています。実行が役立ったかどうかは、以下のwandbプロットを監視します：

1. `val_bpb`（語彙サイズに依存しないbits per byte単位の検証損失） — `step`、`total_training_time`、`total_training_flops`の関数として
2. `core_metric`（DCLM COREスコア）
3. VRAM使用率、`train/mfu`（Model FLOPS使用率）、`train/tok_per_sec`（学習スループット）

例は[こちら](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044)をご覧ください。

重要な点として、nanochatはトランスフォーマーの深さ（depth）という単一の複雑さダイヤルを中心に記述・構成されています。この単一の整数値から、他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、weight decay等）が自動的に決定され、学習されたモデルが計算最適になるようになっています。ユーザーはこれらの設定について考える必要はなく、`--depth`を使ってより小さいまたは大きいモデルを要求するだけで、すべてが「ちゃんと動く」という考え方です。depthをスイープすることで、さまざまなサイズの計算最適モデルからなるnanochatミニシリーズが得られます。GPT-2相当の能力を持つモデル（現時点で最も関心が高い）は、現在のコードではd24〜d26の範囲にあります。ただし、リポジトリへの変更候補は、すべてのdepth設定で機能するほど原則的でなければなりません。

## CPU / MPSでの実行

[runs/runcpu.sh](runs/runcpu.sh)スクリプトは、CPUまたはApple Silicon上で実行する非常にシンプルな例を示しています。学習するLLMのサイズを大幅に縮小し、数十分程度の妥当な学習時間に収めます。この方法では強い結果は得られません。

## 精度 / dtype

nanochatは`torch.amp.autocast`を使用しません。代わりに、精度は`nanochat/common.py`で定義されるグローバルな`COMPUTE_DTYPE`を通じて明示的に管理されます。デフォルトではハードウェアに基づいて自動検出されます：

| ハードウェア | デフォルトdtype | 理由 |
|----------|--------------|-----|
| CUDA SM 80+（A100、H100等） | `bfloat16` | ネイティブbf16テンソルコア |
| CUDA SM < 80（V100、T4等） | `float32` | bf16非対応；`NANOCHAT_DTYPE=float16`でfp16利用可（GradScaler使用） |
| CPU / MPS | `float32` | 低精度テンソルコアなし |

デフォルトは`NANOCHAT_DTYPE`環境変数でオーバーライドできます：

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # fp32を強制
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # bf16を強制
```

仕組み：モデルの重みはfp32で保存されます（オプティマイザの精度のため）が、カスタム`Linear`レイヤーがフォワードパス中に`COMPUTE_DTYPE`にキャストします。エンベディングはメモリ節約のために`COMPUTE_DTYPE`で直接保存されます。これにより、autocastと同じ混合精度のメリットが得られますが、どの処理がどの精度で実行されるかを完全に明示的に制御できます。

注意：`float16`学習では、勾配アンダーフローを防ぐために`base_train.py`で`GradScaler`が自動的に有効になります。SFTもこれをサポートしていますが、RLは現在対応していません。fp16での推論はどこでも問題なく動作します。

## ガイド

役立つ情報を含むガイドをいくつか公開しています（新しい順）：

- [2026年2月1日：100ドル未満でGPT-2を超える：nanochatの旅](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) — 最初のnanochatミニシリーズのモデルを文書化しています。
- nanochatに新しい能力を追加する方法については、[ガイド：strawberryのrを数える（能力の一般的な追加方法）](https://github.com/karpathy/nanochat/discussions/164)をご覧ください。
- nanochatをカスタマイズする方法については、Discussionsの[ガイド：nanochatにアイデンティティを注入する](https://github.com/karpathy/nanochat/discussions/139)をご覧ください。合成データの生成とそのデータをSFTステージに混ぜることで、nanochatのパーソナリティを調整する方法が説明されています。
- [2025年10月13日：nanochat最初の投稿](https://github.com/karpathy/nanochat/discussions/1) — nanochatの紹介です。ただし、一部の情報は非推奨となっており、モデルは現在のmasterよりもかなり古い（結果も劣る）ものです。

## ファイル構造

```
.
├── LICENSE
├── README.md
├── dev
│   ├── gen_synthetic_data.py       # アイデンティティ用の合成データ例
│   ├── generate_logo.html
│   ├── nanochat.png
│   └── repackage_data_reference.py # 事前学習データシャードの生成
├── nanochat
│   ├── __init__.py                 # 空
│   ├── checkpoint_manager.py       # モデルチェックポイントの保存/読み込み
│   ├── common.py                   # 小さなユーティリティ群、QOL改善
│   ├── core_eval.py                # ベースモデルのCOREスコア評価（DCLM論文）
│   ├── dataloader.py               # トークン化分散データローダー
│   ├── dataset.py                  # 事前学習データのダウンロード/読み取りユーティリティ
│   ├── engine.py                   # KVキャッシュによる効率的なモデル推論
│   ├── execution.py                # LLMがツールとしてPythonコードを実行可能にする
│   ├── gpt.py                      # GPT nn.Module トランスフォーマー
│   ├── logo.svg
│   ├── loss_eval.py                # bits per byte の評価（lossの代わり）
│   ├── optim.py                    # AdamW + Muon オプティマイザ、1GPU・分散対応
│   ├── report.py                   # nanochatレポート作成ユーティリティ
│   ├── tokenizer.py                # GPT-4スタイルのBPEトークナイザーラッパー
│   └── ui.html                     # nanochatフロントエンドのHTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # ミニシリーズ学習スクリプト
│   ├── runcpu.sh                   # CPU/MPSでの実行例
│   ├── scaling_laws.sh             # スケーリング則実験
│   └── speedrun.sh                 # 約100ドルのnanochat d20を学習
├── scripts
│   ├── base_eval.py                # ベースモデル：COREスコア、bits per byte、サンプル
│   ├── base_train.py               # ベースモデル：学習
│   ├── chat_cli.py                 # チャットモデル：CLIで会話
│   ├── chat_eval.py                # チャットモデル：評価タスク
│   ├── chat_rl.py                  # チャットモデル：強化学習
│   ├── chat_sft.py                 # チャットモデル：SFT学習
│   ├── chat_web.py                 # チャットモデル：WebUIで会話
│   ├── tok_eval.py                 # トークナイザー：圧縮率の評価
│   └── tok_train.py                # トークナイザー：学習
├── tasks
│   ├── arc.py                      # 多肢選択式の科学問題
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── customjson.py               # 任意のjsonl会話からタスクを作成
│   ├── gsm8k.py                    # 8千問の小学校算数問題
│   ├── humaneval.py                # 名称は不正確；シンプルなPythonコーディングタスク
│   ├── mmlu.py                     # 多肢選択式問題、幅広いトピック
│   ├── smoltalk.py                 # HFのSmolTalk統合データセット
│   └── spellingbee.py              # モデルにスペル/文字数えを教えるタスク
├── tests
│   └── test_engine.py
└── uv.lock
```

## コントリビューション

nanochatの目標は、1,000ドル未満の予算でエンドツーエンドで扱えるマイクロモデルの最先端を改善することです。アクセシビリティは全体的なコストだけでなく、認知的な複雑さにも関わります — nanochatは網羅的に設定可能なLLM「フレームワーク」ではありません。巨大な設定オブジェクト、モデルファクトリ、if-then-elseの怪物はコードベースに存在しません。これは、最初から最後まで実行して会話可能なChatGPTモデルを生成する、単一の、一貫した、最小限の、読みやすい、ハック可能な、最大限にフォーク可能な「強力なベースライン」コードベースです。現在、個人的に最も興味深いのは、GPT-2への到達時間を短縮すること（つまりCOREスコアを0.256525以上にすること）です。現在これには約3時間かかりますが、事前学習ステージの改善によってさらに短縮できます。

現在のAIポリシー：開示。PRを提出する際は、LLMが実質的に貢献した部分で、自分が書いていない、または完全に理解していない部分を申告してください。

## 謝辞

- nanochatという名前は、私の以前のプロジェクト[nanoGPT](https://github.com/karpathy/nanoGPT)に由来しています。nanoGPTは事前学習のみをカバーしていました。
- nanochatは[modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt)にも触発されています。modded-nanoGPTは明確な指標とリーダーボードでnanoGPTリポジトリをゲーミファイし、事前学習に関する多くのアイデアと一部の実装を借用しています。
- [HuggingFace](https://huggingface.co/)のfinewebとsmoltalkに感謝します。
- このプロジェクトの開発に使用した計算リソースを提供してくれた[Lambda](https://lambda.ai/service/gpu-cloud)に感謝します。
- 助言とガイダンスをいただいた主任LLMウィスパラー 🧙‍♂️ Alec Radfordに感謝します。
- nanochatのissue、プルリクエスト、ディスカッションの管理を手伝ってくれたリポジトリの管理者 Sofie [@svlandeg](https://github.com/svlandeg)に感謝します。

## 引用

研究でnanochatが役に立った場合は、以下のように引用してください：

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## ライセンス

MIT

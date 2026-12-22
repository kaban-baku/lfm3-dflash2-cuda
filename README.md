# lfm3-dflash2-cuda

Windows + NVIDIA GPU 向けの、LiquidAI **LFM3-1.7B** 用の非公式・自作推論エンジンです。
Mac 専用の lfm3-metal と同じ **Tree DFlash2**（DFlash2 が出す候補を draft tree にまとめ、本体が 1 回の forward でまとめて検証する投機的デコーディング）方式を CUDA で実装しました。
lfm3-metal のコードは使っていません（lfm3-metal にはライセンスが付いていないため、方式だけを参考に一から書いています）。

[English below](#english)

## 何ができるか

- モデルカードの推奨設定（temperature 0.1・top_k 50・repetition_penalty 1.1）で、RTX 3070 Ti Laptop（8GB）で **約 430 tok/s**（llama.cpp ＋ DFlash2 の約 1.7 倍）
- draft tree の各ノードで本体の分布からサンプルし、DFlash2 の候補が一致したところだけ受理するので、出力の分布は本体だけで 1 トークンずつ生成した場合と同じ（DFlash2 が変えるのは速さだけ）
- llama.cpp と同じ GGUF（`LFM3-1.7B-QAD-Q4_0.gguf`）を読み、出力は llama.cpp とほぼ一致（temperature 0 での次のトークンの一致率 98.8%、不一致はすべて僅差）
- 最大 128K トークンの文脈（既定は 32K）、OpenAI 互換の API サーバー（ストリーミング対応）
- 思考の上限（打ち切り）と、思考の完全ループの検出

対応していないもの：top_p・min_p、top_k は 64 まで、同時に複数のリクエスト（1 件ずつ処理します）。

## 速さ（RTX 3070 Ti Laptop 8GB、6 種のプロンプト）

推奨設定（temperature 0.1・top_k 50・repetition_penalty 1.1）、最大 4,096 トークン、3 シードの平均：

| | tok/s |
|---|---|
| **このエンジン** | **431**（420〜440、4.85 トークン/回） |
| このエンジン（DFlash2 なし） | 124 |
| llama.cpp b13591 | 168（`repeat_last_n` 64 なら 206） |
| llama.cpp + DFlash2 Q4 | 201（`repeat_last_n` 64 なら 242） |
| llama.cpp + DFlash2 BF16 | 202（`repeat_last_n` 64 なら 245） |

- このエンジンの repetition penalty は、HF の transformers と同じくプロンプトを含む全履歴に掛けます。llama.cpp は `repeat_last_n` 32768 でこれにそろえました（既定の 64 は直近 64 トークンだけに掛けるため速い）。
- temperature 0 なら 512 トークンで 447 tok/s（llama.cpp 237、＋DFlash2 253）、2,048 トークンで 482 tok/s（llama.cpp 238、＋DFlash2 300）。

- 長いプロンプト（デコード tok/s）：1K 476 / 4K 313 / 16K 309 / 30K 248（llama.cpp 231 / 222 / 207 / 192）
- プリフィル：約 6,600〜8,400 tok/s（llama.cpp より 1〜12% 遅い）
- API サーバー経由（temperature 0）：約 414 tok/s、最初のトークンまで 63〜124ms
- VRAM 約 3.6〜3.9GB（文脈 32K、読み込み時の最大 4.7GB）、文脈 8K なら約 2.8GB
- 速さはプロンプトで変わります。推奨設定（temperature 0.1・top_k 50・repetition_penalty 1.1）では、数式・JSON は 490〜760 tok/s、メールなど自由な文章は 260〜360 tok/s です。

## 必要なもの

- Windows 11、NVIDIA GPU（Ampere 以降＝RTX 30 系以降、compute capability 8.0 以上）、VRAM 4GB 以上（文脈 32K のとき）
- [CUDA Toolkit 12.4](https://developer.nvidia.com/cuda-12-4-0-download-archive)、Visual Studio Build Tools 2022（「C++ によるデスクトップ開発」）
- Python 3.10〜3.12、PyTorch 2.6（cu124）

初回はカーネルを手元でビルドするので 3〜4 分かかります（2 回目からは数十秒で起動します）。

## 使い方

```bat
python -m venv .venv
.venv\Scripts\pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\download.py          rem モデルを models\ に取得（約 2.3GB）

run.bat scripts\chat.py "投機的デコードを 300 字で説明して"
run.bat scripts\bench.py --tokens 4096
run.bat scripts\server.py --port 8094
```

`run.bat` は MSVC の環境を整えてから `.venv` の Python で実行します。
どのスクリプトも既定は推奨設定（temperature 0.1・top_k 50・repetition_penalty 1.1）です。`--temperature`・`--top-k`・`--repetition-penalty`・`--seed` で変えられ、`--greedy` で temperature 0（repetition_penalty なし）になります。

サーバーは `POST /v1/chat/completions`（`messages`・`max_tokens`・`stream`・`temperature`・`top_k`・`repetition_penalty`・`seed`）に答えます。
独自の項目として `think_budget`（思考の上限トークン数）と `loop_guard`（true／false）も受け付けます。
1 度に 1 件ずつ処理します。

Python から使う場合：

```python
from lfm3tree import Engine
e = Engine("models/LFM3-1.7B-QAD-Q4_0.gguf", "models/LFM3-1.7B", "models/LFM3-1.7B-DFlash2", max_context=32768)
e.capture()
out, cycles, seconds = e.generate("こんにちは", 1024, temperature=0.1, top_k=50, repetition_penalty=1.1)
print(e.tok.decode(out), e.finish)
```

## 思考ループと打ち切り

LFM3 は返答の前に `<think>` で考えます。temperature 0 で 6 種のプロンプトを最大 4,096 トークン生成すると、2 種（コードと日本語の説明）は 4,096 トークンでも思考が終わりませんでした。
中身は同じ文の繰り返しではなく、「テストケースを手で追い直す」「文字数を数え直す」といった確認の繰り返しでした。完全一致のループ検出にも、n-gram の重複率にもかかりません。

効いたのは思考の上限です。`think_budget=1024` にすると、思考が 1,024 トークンを超えた時点で `\n</think>\n\n` を差し込みます。こうすると 6 種すべてが答えを最後まで書いて終わりました（思考が上限より短いプロンプトの出力は変わりません）。

| プロンプト | 上限なし | think_budget=1024 |
|---|---|---|
| 数式 / JSON | 584 / 929 トークンで終了 | 同じ |
| コード | 4,096 で打ち切れず | 1,639 で終了（関数とテスト 2 件） |
| 旅行の計画 | 4,005 で終了（思考 2,864） | 2,028 で終了 |
| 日本語の説明 | 4,096 で打ち切れず | 1,153 で終了 |
| 日本語のメール | 1,631 で終了（思考 1,206） | 1,380 で終了 |

推奨設定（temperature 0.1・top_k 50・repetition_penalty 1.1）では、思考は 3 シード × 6 種の 18 回すべてで終わりました。答えまで書き終えたのは 17 回です（残り 1 回はコードの問いで、思考が 4,093 トークンまで続きました）。
思考を短く抑えたいときは `think_budget` を使ってください（1,024 にすると 18 回すべてが答えまで終わり、生成量は約 38% 減りました）。

`loop_guard=True` は、同じトークン列が 150 トークン以上続く完全なループを検出します。思考中なら思考を閉じ、答えの途中なら生成を止めます。今回の 6 種では一度も作動しませんでした。保険として残しています。

## 仕組み（概要）

1. DFlash2（5 層の drafter）が 16 行のブロックで次の候補を出し、上位 15 個を draft tree（best-first）にまとめる
2. 本体が「直前のトークン＋draft tree の 15 ノード」を祖先マスクつきの 1 回の forward で検証する。各ノードで本体の分布から 1 トークンを選び（temperature 0 なら最上位、それ以外は temperature・top_k・repetition_penalty を掛けてサンプル。repetition_penalty はそのノードの祖先も履歴に含める）、選んだトークンが子にある限り tree を下って受理する
3. 検証・確定（受理したトークンの KV をキャッシュに書き込む）・DFlash2 の候補出しをそれぞれ CUDA Graph にし、Q4_0 の行列積は自作の mma.sync カーネルで行う
4. 長い文脈では、スライディング窓の層は直近 256 トークンだけを読み、全文脈の層は 1,024 トークンごとに分けて LSE で合成する

## 注意

- 非公式です。Liquid AI・z-lab・Inco AI・llama.cpp のいずれとも関係ありません。
- モデルの重みは含みません。`scripts/download.py` が Hugging Face から取得します。モデルは **LFM Open License v1.0** です。使う前に読み、条件（商用利用の年商の上限など）に従ってください。
- 動作を確認した GPU は RTX 3070 Ti Laptop だけです。
- llama.cpp（MIT License）の `gguf` パッケージを依存として使っています。モデルの組み立ては llama.cpp の LFM3・DFlash2 の実装を読んで書きました（コードの写しはありません）。詳しくは `NOTICE.md`。

## 出典

- **DFlash / DFlash 2**（方式の開発元：z-lab / Inco AI）：[論文](https://arxiv.org/abs/2602.06036)、[DFlash 2 の紹介記事](https://inco.ai/blog/dflash2/)、[z-lab/dflash](https://github.com/z-lab/dflash)
- **LFM3-DFlash2**（LFM3 用の drafter、Liquid AI）：[紹介記事](https://www.liquid.ai/blog/lfm3-dflash2)、[LiquidAI/LFM3-1.7B-DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2)
- **lfm3-metal**（draft tree で検証する Apple silicon 用エンジン、Liquid AI）：[Liquid4All/lfm3-metal](https://github.com/Liquid4All/lfm3-metal)

## ライセンス

MIT License（`LICENSE`）。対象はこのリポジトリのコードだけで、モデルの重みは含みません。

---

<a id="english"></a>
## English

Unofficial inference engine for LiquidAI **LFM3-1.7B** on Windows + NVIDIA GPUs.
It implements the same **Tree DFlash2** approach as the Mac-only lfm3-metal in CUDA: the DFlash2 drafts are arranged as a tree, and the target verifies the whole tree in one pass.
No lfm3-metal code is used. lfm3-metal has no license, so this engine follows only the approach and was written from scratch.

- About **430 tok/s** with the model card's recommended sampling (temperature 0.1, top_k 50, repetition_penalty 1.1) on an RTX 3070 Ti Laptop (8 GB): 6 prompts, up to 4,096 tokens, mean of 3 seeds. With the same settings, llama.cpp b13591 gives 168 tok/s and 201 tok/s with DFlash2 Q4; with its default `repeat_last_n` 64 it gives 206 and 242 tok/s.
- Each tree node samples from the target's own distribution, and a draft token is accepted only where it matches. The output distribution is therefore the same as plain token-by-token sampling; the drafter only changes the speed.
- Greedy decoding: 447 tok/s at 512 tokens (llama.cpp 237) and 482 tok/s at 2,048 tokens (llama.cpp 238, or 300 with DFlash2).
- Reads the same GGUF as llama.cpp (`LFM3-1.7B-QAD-Q4_0.gguf`). Next-token agreement with llama.cpp is 98.8%, and every mismatch is a near-tie.
- Up to 128K context and an OpenAI-compatible server with streaming.
- A thinking budget (`think_budget`) and an exact-loop guard (`loop_guard`).
- Not supported: top_p and min_p, top_k above 64, and concurrent requests.

Requirements:
- Windows 11 and an NVIDIA GPU with compute capability 8.0 or higher (RTX 30 series or later).
- CUDA Toolkit 12.4 and Visual Studio Build Tools 2022 (C++ workload).
- PyTorch 2.6 (cu124).

The first run builds the kernels, which takes 3–4 minutes. See the Japanese section for the commands.

Thinking loops: at temperature 0, 2 of the 6 test prompts never closed `<think>` within 4,096 tokens. The model kept re-checking its work rather than repeating text verbatim. With `think_budget=1024`, the engine inserts `\n</think>\n\n` after 1,024 thinking tokens, and all 6 prompts then produced complete answers. With the recommended settings (temperature 0.1, top_k 50, repetition_penalty 1.1), the thinking ended in all 18 runs (3 seeds x 6 prompts).

Credits: DFlash and DFlash 2 were developed by z-lab / Inco AI ([paper](https://arxiv.org/abs/2602.06036), [DFlash 2 blog post](https://inco.ai/blog/dflash2/), [code](https://github.com/z-lab/dflash)). LFM3-DFlash2, the drafter for LFM3, and [lfm3-metal](https://github.com/Liquid4All/lfm3-metal), the engine that verifies draft trees, are by Liquid AI.

The model weights are not included. They are under the **LFM Open License v1.0**; read it before use. This project is not affiliated with Liquid AI, z-lab, Inco AI or llama.cpp. The code is under the MIT License; see `NOTICE.md` for third-party notes.

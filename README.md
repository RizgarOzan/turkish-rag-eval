# turkish-rag-eval

[![PyPI](https://img.shields.io/pypi/v/turkish-rag-eval)](https://pypi.org/project/turkish-rag-eval/)
[![validate](https://github.com/RizgarOzan/turkish-rag-eval/actions/workflows/validate.yml/badge.svg)](https://github.com/RizgarOzan/turkish-rag-eval/actions/workflows/validate.yml)
[![licence: MIT + CC BY-SA 4.0](https://img.shields.io/badge/licence-MIT%20%2B%20CC%20BY--SA%204.0-blue)](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/NOTICE.md)
[![dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-RizgarOzan%2Fturkish--rag--eval-yellow)](https://huggingface.co/datasets/RizgarOzan/turkish-rag-eval)

A benchmark and CLI for retrieval in Turkish RAG pipelines. It compares three
chunking strategies, four retrievers and six embedding models on a
hand-labelled Turkish gold set, with confidence intervals and query cost, and
runs the same comparison on your own documents.

### Two questions where the ranking changes

On 58 Turkish questions, sentence BM25
found the answer in the first five results 37 times. Hierarchical hybrid
search did it 40 times. The averages hide some reversals.

| Question | Sentence BM25 | Hierarchical dense | Hierarchical hybrid |
|---|---:|---:|---:|
| q008 · Astımın kalıtımla ilgisi ne kadar güçlü? | 1 | miss | 7 |
| q022 · Unutkanlık hastalığında genetik sebeplerin payı ne kadar? | miss | 4 | 1 |

Each number is the rank of the first passage containing the labelled answer
in the correct document. A miss means no match in the first ten. The BM25
column uses five-character stems. These configurations differ in chunking
as well as retrieval.

<details>
<summary>Compare all 58 questions · Tüm soruları karşılaştır</summary>

| Question | Sentence BM25 | Hierarchical dense | Hierarchical hybrid |
|---|---:|---:|---:|
| q001 · Şeker hastalığı teşhisi konan kişilerin ne kadarında ketoasidoz da bulunuyor? | 1 | 2 | 1 |
| q002 · Çocuklarda tip 1 şeker hastalığı belirtileri ne kadar sürede ortaya çıkar? | miss | 1 | 4 |
| q003 · Jüvenil diyabet terimi yerine bugün hangi isim kullanılıyor? | 1 | 1 | 1 |
| q004 · Şeker hastalığı için tarama hangi yaş aralığında öneriliyor? | 1 | miss | 1 |
| q005 · Tip 1 diyabetin kesin bir çözümü var mı? | 8 | 1 | 1 |
| q006 · Nefes darlığı hastalığının görülme oranı ülkelere göre ne kadar değişiyor? | miss | 1 | miss |
| q007 · Astım yüzünden yılda kaç kişi hayatını kaybediyor? | 4 | 1 | 1 |
| q008 · Astımın kalıtımla ilgisi ne kadar güçlü? | 1 | miss | 7 |
| q009 · Küçük yaşta erkek ve kız çocukları arasında astım sıklığı farkı var mı? | 1 | 2 | 1 |
| q010 · Astımı ilk kez tıbbi olarak kim tarif etti? | 1 | 9 | 1 |
| q011 · Baş ağrısı krizlerinde görme bozukluğu yaşayanların oranı nedir? | miss | 7 | 5 |
| q012 · Migren atağı öncesi habercisi olan belirtiler ne kadar önce başlar? | 1 | 1 | 1 |
| q013 · Migren ağrısı her zaman başın tek yanında mı olur? | 5 | 1 | 1 |
| q014 · Aura evresi ne kadar sürer? | 3 | 1 | 1 |
| q015 · Migrende hangi nörotransmitterin rolü olduğu düşünülüyor? | 1 | 1 | 1 |
| q016 · Nezle benzeri hastalık kaç günde kendiliğinden geçer? | miss | miss | miss |
| q017 · 1918 salgını ilk nerede görüldü? | 1 | 1 | 1 |
| q018 · Böbrekte taş oluşan biri tekrar taş düşürme riskiyle karşılaşır mı? | 3 | 1 | 1 |
| q019 · Böbrek taşı ağrısı ne kadar sürer? | miss | 2 | 6 |
| q020 · Dünya nüfusunun ne kadarı hayatı boyunca böbrek taşı yaşıyor? | 1 | 1 | 1 |
| q021 · İdrarda sitrat düşüklüğü hangi eşikle tanımlanır? | 1 | 3 | 1 |
| q022 · Unutkanlık hastalığında genetik sebeplerin payı ne kadar? | miss | 4 | 1 |
| q023 · Alzheimer hastalarının ne kadarında sanrı görülür? | 2 | miss | 4 |
| q024 · Damardan giren bir maddeye karşı ağır alerjik tepki ne kadar çabuk başlar? | miss | 8 | miss |
| q025 · Penisiline bağlı ağır alerji ne sıklıkla görülüyor? | 1 | miss | 8 |
| q026 · Anafilakside nabız her zaman hızlanır mı? | 1 | 8 | 1 |
| q027 · Sosyal kaygı sorunu olanlarda belirtiler ne zaman başlıyor? | 1 | 1 | 2 |
| q028 · Travma sonrası stres bozukluğu her yıl kaç kişiyi etkiliyor? | 1 | 3 | 1 |
| q029 · OKB kaygı bozuklukları arasında mı sayılıyor? | 3 | 2 | 2 |
| q030 · Apandis iltihabı insanların ne kadarında görülüyor? | 5 | 6 | 1 |
| q031 · Apandis ameliyatında kesi ne kadar büyüklükte yapılıyor? | 1 | 1 | 1 |
| q032 · Damar sertliğinde tıkanmaların çoğu ne kadar daralmada meydana gelir? | miss | miss | miss |
| q033 · İki uçlu duygudurum bozukluğunda kalıtımın payı ne kadar? | miss | miss | miss |
| q034 · Bacak damarında pıhtı kollarda da olur mu? | 2 | 5 | 1 |
| q035 · Damar pıhtısı ne zaman kronik sayılır? | miss | miss | miss |
| q036 · Cilt iltihabı ruh sağlığını etkiliyor mu? | miss | miss | miss |
| q037 · Sara hastalığında tedaviye yanıt oranı nedir? | miss | miss | miss |
| q038 · Nöbetleri duran hastalarda ilaç ne kadar sürdürülür? | 1 | miss | 5 |
| q039 · Hangi vitamin eksikliği nöbetlere yol açabiliyor? | miss | miss | miss |
| q040 · Yaygın kas ağrısı sendromunda kaç hassas nokta tanımlanmış? | 2 | 2 | 1 |
| q041 · Romatizma hastalarında fibromiyalji ne sıklıkla eşlik ediyor? | 2 | 1 | 1 |
| q042 · Göz içi basıncı kaça kadar normal kabul edilir? | 1 | 1 | 1 |
| q043 · Ürik asit birikimi hastalığının ana sebebi nedir? | 5 | miss | 8 |
| q044 · Gut hastalarında metabolik sendrom ne kadar sık görülür? | 2 | 2 | 2 |
| q045 · Sarılık virüsü bulaştıktan ne kadar sonra belirti verir? | miss | 2 | miss |
| q046 · Hepatit C kaç kişide ağır belirti yapıyor? | miss | 4 | 5 |
| q047 · Hepatit C taşıyanlarda karaciğer sertleşmesi ne kadar sürede gelişir? | miss | 6 | 9 |
| q048 · Tiroit az çalıştığında hormon değerleri nasıl çıkar? | 4 | 7 | 5 |
| q049 · Kalp krizi ağrısı ne kadar sürer ve pozisyonla değişir mi? | 1 | miss | 1 |
| q050 · Sigaranın kalp damar hastalıklarındaki payı nedir? | miss | miss | 10 |
| q051 · Kan nakli hangi hemoglobin değerinin altında gerekir? | 3 | 4 | 4 |
| q052 · Göz merceği ameliyatı ilk kim tarafından tanımlandı? | 1 | 1 | 1 |
| q053 · Sigara dumanında kaç kimyasal madde bulunuyor? | miss | 1 | 4 |
| q054 · Beyin zarı iltihabının en sık belirtisi nedir? | miss | miss | miss |
| q055 · Yetişkinlerde bakteriyel menenjite en çok hangi mikroplar yol açıyor? | 2 | miss | 3 |
| q056 · MS hastalığı en çok hangi yaş grubunu etkiliyor? | 4 | miss | miss |
| q057 · Aşırı kiloda genetik faktörlerin rolü ne kadar? | miss | 2 | 1 |
| q058 · Emzirmeye doğumdan ne kadar sonra başlanmalı? | 1 | 1 | 1 |

Check the rankings against the saved relevance arrays for [BM25](results/perquery_sentence_bm25_stem5.json), [dense](results/perquery_hierarchical_dense.json), [hybrid](results/perquery_hierarchical_hybrid_rrf.json).

</details>

[Run on a CPU](#try-it-on-a-cpu) · [Use your own files](docs/usage.md) · [Review one question in Turkish](#bir-soruyu-incele) · [Compare models](docs/results.md)

## Try it on a CPU

Run this in a fresh checkout. The repository includes the questions and
Wikipedia snapshot. Both BM25 variants run without downloading a model.

```bash
git clone https://github.com/RizgarOzan/turkish-rag-eval.git
cd turkish-rag-eval
python -m pip install -e .
turkish-rag-eval run --retrievers bm25_nostem bm25_stem5 --out ../first-run
```

Look for the sentence rows in the terminal. On the bundled data, stemming
moves nDCG@10 from 0.411 to 0.510. Open `../first-run/summary.json` for all six
configurations. Keep your output outside `results/` to preserve the reference run.

## Bir soruyu incele

Türkçe okuyabiliyorsan kurulum yapmadan da katkı verebilirsin.
[Coğrafya sorularından birini seç](https://github.com/RizgarOzan/turkish-rag-eval/issues/24)
ve yanındaki kaynak bağlantısını aç. Sorunun tek bir doğru cevabı var mı?
[Taslakta](data/eval/contrib/llm-draft-cografya.json) işaretlenen cümle bu cevabı destekliyor mu?

Sorun bulursan aynı işin altına soru kodunu, kaynak bağlantısını ve önerdiğin
düzeltmeyi yaz. Örneğin `llm-cografya-001` sorusunda bölgenin adı geçmiyor.
Soru tek başına okunduğunda hangi bölgenin kastedildiği anlaşılıyor mu?

Yorum bırakmak için on soruyu birden üstlenmen gerekmiyor. Değişikliği
kendin yapmak istersen [inceleme kurallarına](CONTRIBUTING.md#review-drafted-questions)
bak. [Diğer açık incelemeler](https://github.com/RizgarOzan/turkish-rag-eval/issues?q=is%3Aissue+is%3Aopen+label%3Ahuman-review)
arasından başka bir konu da seçebilirsin.

## Use the benchmark elsewhere

[Run the article check in CI](.github/workflows/article-retrieval.yml) with
[RAG Regression Check](https://github.com/marketplace/actions/rag-regression-check).
The [exporter](docs/export_rankings.py) ranks sentence chunks with BM25 and
keeps the first five distinct articles with positive scores. The labelled
article appears in the top five for 55 of 58 questions. This is an easier
test than finding the answer passage in the table below.

On a pull request, CI runs the base and proposed retrieval code against the
same questions, corpus and dependency versions. On a push to main it compares
with the previous commit. [Run it manually](https://github.com/RizgarOzan/turkish-rag-eval/actions/workflows/article-retrieval.yml)
to compare against the stored reference instead. A drop in any metric at
five results fails the check. Stale runs on the same branch are cancelled.

To reproduce the manual check, run `python docs/export_rankings.py > candidate.json` after
installation. Compare the output with the [reference rankings](docs/bm25-articles.json)
before updating the baseline. A change to the corpus or labels needs a fresh
comparison on the same data.

To compare embedding models on the same data, use MTEB's
[`TurkishRAGEvalRetrieval`](https://github.com/embeddings-benchmark/mteb/blob/46446fd2c0059e4e60f9e86b8b065f3445416677/mteb/tasks/retrieval/tur/turkish_rag_eval.py)
task. For an example outside Python, see the
[hybrid search results in dotnet-rag-eval](https://github.com/mert-turkoglu/dotnet-rag-eval/blob/e29d7a488081f34862436651d8a0028e1cd7b31f/results/hybrid/summary.md).
That report separates the 58 human-written queries from the expanded set
of 296, which includes 238 draft questions.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RizgarOzan/turkish-rag-eval/main/docs/media/ask-q034-dark.gif">
  <img alt="turkish-rag-eval ask q034: four retrievers answer one Turkish question side by side; only the hybrid ranking puts the chunk that holds the answer first" src="https://raw.githubusercontent.com/RizgarOzan/turkish-rag-eval/main/docs/media/ask-q034.gif">
</picture>

One question, four retrievers: only the hybrid finds the symptoms section of
the right article ([the transcript](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/docs/usage.md#one-question-at-a-time)).

Contents: [What it found](docs/DETAILS.md#what-it-found) · [Results](#results) ·
[Why not an existing benchmark](docs/DETAILS.md#why-not-an-existing-benchmark) · [Install](docs/DETAILS.md#install) ·
[Commands](docs/DETAILS.md#commands) · [Gold set](docs/DETAILS.md#gold-set) · [Limits](docs/DETAILS.md#limits) · [Contribute](docs/DETAILS.md#contribute)

## Results

58 queries, default embedding model `paraphrase-multilingual-MiniLM-L12-v2`,
CPU only. Intervals are 95% bootstrap over queries; `turkish-rag-eval report`
regenerates this table.

| Chunking | Retriever | nDCG@10 | 95% CI | R@5 | MRR | P95 |
|---|---|---|---|---|---|---|
| **hierarchical** | **hybrid_rrf** | **0.613** | [0.508, 0.716] | 0.690 | 0.559 | 37 ms |
| sentence | hybrid_rrf | 0.558 | [0.453, 0.662] | 0.621 | 0.500 | 27 ms |
| fixed | hybrid_rrf | 0.517 | [0.404, 0.629] | 0.578 | 0.484 | 31 ms |
| sentence | bm25_stem5 | 0.510 | [0.403, 0.621] | 0.638 | 0.462 | 4 ms |
| hierarchical | dense | 0.501 | [0.396, 0.606] | 0.569 | 0.441 | 30 ms |
| hierarchical | bm25_stem5 | 0.494 | [0.386, 0.605] | 0.569 | 0.444 | 8 ms |
| fixed | bm25_stem5 | 0.476 | [0.371, 0.585] | 0.526 | 0.421 | 4 ms |
| sentence | dense | 0.461 | [0.356, 0.567] | 0.552 | 0.410 | 21 ms |
| fixed | dense | 0.446 | [0.341, 0.555] | 0.491 | 0.402 | 25 ms |
| sentence | bm25_nostem | 0.411 | [0.308, 0.515] | 0.483 | 0.356 | 4 ms |
| fixed | bm25_nostem | 0.387 | [0.290, 0.487] | 0.414 | 0.319 | 3 ms |
| hierarchical | bm25_nostem | 0.383 | [0.285, 0.482] | 0.500 | 0.319 | 6 ms |

Everything else measured so far is in
[docs/results.md](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/docs/results.md):
the model leaderboard with paired intervals, groundedness of eight generators,
the stem-length and chunk-size sweeps, reranking, the stress test, int8, GPU
and ONNX timings, and the `serve` load test. Tests rebuild every table there
from the committed files in `results/`.

### Limits

- 58 queries is a small set; most of the table's ordering is not resolved by this much data.
- The corpus is Wikipedia, so absolute scores are optimistic; the useful part is the comparison between configurations on the same corpus.
- The 58 human questions have one annotator.

Full list: [docs/DETAILS.md#limits](docs/DETAILS.md#limits).

## Licence

Code MIT ([LICENSE](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/LICENSE)).
Data under `data/` is Turkish Wikipedia, CC BY-SA 4.0
([NOTICE.md](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/NOTICE.md)).

## More

Architecture, design notes, full measurements and everything else: **[docs/DETAILS.md](docs/DETAILS.md)**.

# Results

- Parameters: 30.1 M
- Training speech: 200.7 h (143,162 utterances)
- Tokens: 1000 BPE, character space: natural
- Decoding weights, tuned on dev only: {'ctc': 0.3, 'lm': 0.2, 'bonus': 0.0}

Training hours by corpus (MGB-5 counts each of its annotators separately): MGB3 4.4, MGB5 42.1, CV-ar 32.4, Libri 40.8, CV-fr 20.2, SADA 61.2

## Test sets

| Test set | Hours | WER | CER | WER after spelling normalisation | TW | Paper WER |
|---|---|---|---|---|---|---|
| MGB-3 (Egyptian) | 5.2 | 50.8 | 24.2 | 50.0 | – | 35.2 |
| MGB-5 (Moroccan) | 8.2 | 64.8 | 32.8 | 64.3 | – | 61.3 |
| Common Voice (MSA) | 3.0 | 28.2 | 11.1 | 27.2 | – | – |
| Common Voice French | 2.4 | 40.6 | 16.5 | 40.6 | – | 18.2 |
| LibriSpeech clean | 3.1 | 16.6 | 6.2 | 16.6 | – | 8.6 |
| LibriSpeech other | 2.8 | 31.6 | 14.4 | 31.6 | – | 16.5 |
| Casablanca (dialects) | 6.8 | 74.6 | 35.4 | 72.1 | – | – |
| Mixat (Emirati-English) | 3.1 | 57.5 | 27.0 | 55.7 | 57.2 | – |
| Egyptian-English | 1.7 | 71.7 | 44.1 | 67.9 | 71.4 | – |
| SADA (Saudi) | 2.5 | 44.0 | 18.9 | 41.7 | – | – |

Notes: for MGB-3, WER is the average over its four annotators. Paper numbers come from its large model (about 1,000 h). LibriSpeech and French rows here use up to 1,500 clips, not the full test sets. The French row uses Common Voice 17, not the paper's version.

Not evaluated because the download failed: Casablanca Jordan.

## Zero-shot Whisper-small on the same clips

A pretrained outside reference, not fine-tuned. WER above 100% means it inserted many extra words. Our model was trained on the same corpora as most of these sets; Casablanca, Mixat and Egyptian-English are corpora it never saw in training.

| Test set | Clips | This model | Whisper-small |
|---|---|---|---|
| MGB-5 (Moroccan) | 300 | 65.3 | 134.8 |
| Common Voice (MSA) | 300 | 26.3 | 41.5 |
| Common Voice French | 300 | 42.4 | 24.8 |
| LibriSpeech clean | 300 | 17.3 | 4.8 |
| LibriSpeech other | 300 | 30.5 | 7.6 |
| Casablanca (dialects) | 300 | 75.2 | 100.5 |
| Mixat (Emirati-English) | 300 | 58.2 | 62.0 |
| Egyptian-English | 300 | 72.6 | 83.0 |
| SADA (Saudi) | 300 | 42.9 | 109.9 |

## By dialect

| Test set | Group | WER | CER | Utterances |
|---|---|---|---|---|
| Casablanca (dialects) | UAE | 59.6 | 23.4 | 813 |
| Casablanca (dialects) | Palestine | 68.9 | 29.4 | 667 |
| Casablanca (dialects) | Morocco | 71.3 | 30.3 | 1045 |
| Casablanca (dialects) | Egypt | 72.0 | 36.9 | 845 |
| Casablanca (dialects) | Yemen | 78.0 | 36.6 | 802 |
| Casablanca (dialects) | Algeria | 83.8 | 39.7 | 843 |
| Casablanca (dialects) | Mauritania | 88.3 | 50.9 | 953 |
| SADA (Saudi) | ModernStandardArabic | 40.6 | 15.2 | 94 |
| SADA (Saudi) | Najdi | 43.4 | 18.8 | 1028 |
| SADA (Saudi) | Khaliji | 43.6 | 18.7 | 680 |
| SADA (Saudi) | Hijazi | 45.0 | 19.3 | 381 |
| SADA (Saudi) | Egyptian | 58.5 | 29.2 | 66 |

## By speaker gender

| Test set | Group | WER | CER | Utterances |
|---|---|---|---|---|
| Common Voice (MSA) | female | 21.0 | 7.6 | 405 |
| Common Voice (MSA) | male | 28.2 | 11.5 | 1090 |
| Common Voice (MSA) | unknown | 31.3 | 12.2 | 1005 |
| Common Voice French | unknown | 40.4 | 16.5 | 1322 |
| Common Voice French | male | 42.1 | 16.9 | 145 |
| Common Voice French | female | 43.2 | 15.3 | 33 |
| Casablanca (dialects) | male | 73.7 | 35.1 | 4263 |
| Casablanca (dialects) | female | 76.6 | 36.0 | 1602 |
| Casablanca (dialects) | unknown | 83.4 | 40.6 | 103 |
| SADA (Saudi) | female | 40.2 | 15.9 | 432 |
| SADA (Saudi) | male | 44.8 | 19.5 | 1837 |

## By speaker age

| Test set | Group | WER | CER | Utterances |
|---|---|---|---|---|
| Common Voice (MSA) | fourties | 18.7 | 6.6 | 83 |
| Common Voice (MSA) | twenties | 25.7 | 10.4 | 882 |
| Common Voice (MSA) | thirties | 29.3 | 11.7 | 395 |
| Common Voice (MSA) | unknown | 30.5 | 11.8 | 1014 |
| Common Voice (MSA) | teens | 32.4 | 12.8 | 108 |
| Common Voice French | twenties | 39.5 | 16.7 | 59 |
| Common Voice French | unknown | 40.4 | 16.5 | 1320 |
| Common Voice French | thirties | 44.2 | 16.5 | 32 |
| SADA (Saudi) | Elderly | 42.5 | 16.3 | 91 |
| SADA (Saudi) | Adult | 43.8 | 18.9 | 2145 |

## Code-switching

| Test set | WER | TW | Mean CMI | English words recognised in Latin script |
|---|---|---|---|---|
| Mixat (Emirati-English) | 57.5 | 57.2 | 11.6 | 12.1% |
| Egyptian-English | 71.7 | 71.4 | 21.7 | 6.1% |

## Error analysis

| Test set | Sub | Del | Ins | Main causes of substitutions |
|---|---|---|---|---|
| MGB-3 (Egyptian) | 36.5 | 13.9 | 1.4 | different word 68.5%; prefix or suffix attached/missing 15.8%; long vowel written or dropped 11.4% |
| MGB-5 (Moroccan) | 41.3 | 21.4 | 2.2 | different word 71.8%; prefix or suffix attached/missing 14.0%; long vowel written or dropped 12.7% |
| Common Voice (MSA) | 23.4 | 3.3 | 1.5 | different word 54.1%; long vowel written or dropped 17.8%; prefix or suffix attached/missing 13.5% |
| Common Voice French | 32.0 | 6.0 | 2.6 | different word 77.7%; prefix or suffix attached/missing 22.1%; wrong script (partial or full transliteration) 0.2% |
| LibriSpeech clean | 13.1 | 1.7 | 1.8 | different word 80.7%; prefix or suffix attached/missing 19.2%; wrong script (partial or full transliteration) 0.1% |
| LibriSpeech other | 25.1 | 3.9 | 2.6 | different word 84.4%; prefix or suffix attached/missing 15.1%; wrong script (partial or full transliteration) 0.5% |
| Casablanca (dialects) | 52.2 | 20.8 | 1.5 | different word 76.9%; prefix or suffix attached/missing 10.3%; long vowel written or dropped 9.0% |
| Mixat (Emirati-English) | 43.5 | 11.7 | 2.4 | different word 51.9%; wrong script (partial or full transliteration) 22.0%; prefix or suffix attached/missing 13.2% |
| Egyptian-English | 51.0 | 17.6 | 3.1 | different word 50.9%; wrong script (partial or full transliteration) 31.2%; prefix or suffix attached/missing 7.7% |
| SADA (Saudi) | 32.3 | 9.6 | 2.2 | different word 62.7%; prefix or suffix attached/missing 17.4%; long vowel written or dropped 13.3% |

Most frequent substitutions (reference → output):

- **MGB-3 (Egyptian):** فيه → في (160), إنت → أنت (82), أ → أأ (57), لاء → لا (50), اللا → ال (45), يعنى → يعني (42)
- **MGB-5 (Moroccan):** اللي → لي (123), لي → اللي (102), غدي → غادي (81), أ → أه (81), الي → اللي (80), هد → هاد (79)
- **Common Voice (MSA):** ان → أن (7), هو → وهو (4), الى → إلى (4), أن → un (4), الرضا → الرضى (4), ابن → بن (3)
- **Common Voice French:** et → est (24), l → la (21), est → et (17), ces → ses (14), aux → au (13), du → de (11)
- **LibriSpeech clean:** in → and (54), and → in (47), a → the (18), is → as (13), the → a (13), our → are (11)
- **LibriSpeech other:** and → in (45), in → and (38), the → a (38), a → the (19), the → to (19), gordon → garden (17)
- **Casablanca (dialects):** انا → أنا (145), و → أو (128), لا → ولا (109), احنا → إحنا (58), لي → اللي (50), الله → والله (41)
- **Mixat (Emirati-English):** شي → شيء (87), okay → أوكي (83), انا → أنا (24), إن → أن (19), اللي → لي (18), okay → أوكيع (15)
- **Egyptian-English:** انا → أنا (35), okay → أوكي (34), فى → في (31), ان → إن (29), أن → إن (26), يعنى → يعني (24)
- **SADA (Saudi):** إللي → اللي (44), أنت → إنت (32), انا → أنا (21), شي → شيء (20), هذه → هذي (18), شيء → شي (18)

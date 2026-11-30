# M4 Error Analysis — E1 (pretrained) vs E2 (LoRA) on frozen test split

- Utterances compared: 154
- Mean utt-level WER: E1 58.71% -> E2 13.47%
- Improved: 100 | Regressed: 7 | Unchanged: 47

## Per-speaker mean WER
| speaker | E1 | E2 | delta |
|---|---|---|---|
| 01M | 79.0% | 41.5% | -37.5 |
| 03F | 59.3% | 10.2% | -49.1 |
| 11M | 93.0% | 11.7% | -81.3 |
| 16M | 28.6% | 0.3% | -28.3 |
| 30F | 32.6% | 3.2% | -29.4 |

## Nonword (secondary)
- WER: 303.88% -> 207.77% | CER: 319.39% -> 145.15% | Insertions: 239 -> 116

## Top substitution patterns E1
- a->i (x23)
- shaun->sean (x7)
- stewarts->stuarts (x7)
- one->ten (x5)
- a->the (x5)
- chap->chat (x3)
- charlies->is (x3)
- tool->two (x3)
- tore->tour (x3)
- sitting->setting (x3)
- sock->got (x2)
- tore->core (x2)
- a->ako (x2)
- sea->see (x2)
- a->assure (x2)

## Top substitution patterns E2
- tore->core (x2)
- scrambled->scramble (x2)
- saw->still (x2)
- sam->stand (x2)
- bus->grass (x2)
- i->im (x2)
- sock->scot (x1)
- sore->gore (x1)
- shack->step (x1)
- chap->chat (x1)
- suit->sleep (x1)
- sip->stit (x1)
- tool->cool (x1)
- tip->kit (x1)
- top->cop (x1)

## Biggest improvements (10)
- **03F-Assessment-012A** (900.0% -> 0.0%)
  - ref: `bang`
  - E1: `oh hang on bang bang you do it good girl`
  - E2: `bang`
- **11M-Assessment-015A** (300.0% -> 0.0%)
  - ref: `bang`
  - E1: `lets get one`
  - E2: `bang`
- **11M-Assessment-046C** (350.0% -> 50.0%)
  - ref: `the hamster scrambled up stewarts sleeve`
  - E1: `scrambled up stewets sleeve the scrambled to the scrambled sleeve good boy lets try that one again the hamster scrambled up scrampled up stewarts sleeve good boy`
  - E2: `the scramble chewed up scrambled sleeve`
- **03F-Assessment-034C** (271.4% -> 0.0%)
  - ref: `funny shaun is washing a dirty dish`
  - E1: `youre too quick funny sean is washing a dirty dish you try it without me funny sean is washing the dirty dish your turn okay`
  - E2: `funny shaun is washing a dirty dish`
- **30F-Assessment-029A** (225.0% -> 0.0%)
  - ref: `a can a cheer a shock a sack`
  - E1: `a can a cheer a shulk a sack a can a cheer a shulk a snack and a sack at the end sack good girl`
  - E2: `a can a cheer a shock a sack`
- **16M-Assessment-013A** (200.0% -> 0.0%)
  - ref: `bang`
  - E1: `bang bang bang`
  - E2: `bang`
- **30F-Assessment-012A** (200.0% -> 0.0%)
  - ref: `bang`
  - E1: `bang bang bang`
  - E2: `bang`
- **11M-Assessment-054C** (214.3% -> 28.6%)
  - ref: `funny shaun is washing a dirty dish`
  - E1: `mom is washing a dirty dash i need to show him how to wash it that is it`
  - E2: `one is washing a dirty dish`
- **11M-Assessment-057C** (216.7% -> 33.3%)
  - ref: `the hamster scrambled up stewarts sleeve`
  - E1: `the hamster scrambled up stuarts sleeve good boy well do that one in bits okay so the hamster`
  - E2: `the hamster scrambled up`
- **11M-Assessment-042C** (171.4% -> 0.0%)
  - ref: `baby garys got a bag of lego`
  - E1: `garys got a bag of legos baby gary yeah thats good lets try that one again`
  - E2: `baby garys got a bag of lego`

## Biggest regressions (10)
- **03F-Assessment-002A** (18.2% -> 81.8%)
  - ref: `one two three four five six seven eight nine one zero`
  - E1: `one two three four five six seven eight nine ten`
  - E2: `one two`
- **01M-Assessment-032C** (60.0% -> 80.0%)
  - ref: `my daddy mended a door`
  - E1: `my government is a goal`
  - E2: `my cara made me a gore`
- **01M-Assessment-041C** (66.7% -> 83.3%)
  - ref: `the phone fell off the shelf`
  - E1: `lets blow this guy off the shelf`
  - E2: `the spoons got a lovely shell`
- **03F-Assessment-042C** (16.7% -> 33.3%)
  - ref: `the hamster scrambled up stewarts sleeve`
  - E1: `the hamster scrambled up stuarts sleeve`
  - E2: `the hamster scrambled up stew at sleeve`
- **03F-Assessment-030C** (0.0% -> 14.3%)
  - ref: `tiny tim is putting a hat on`
  - E1: `tiny tim is putting a hat on`
  - E2: `tiny tin is putting a hat on`
- **11M-Assessment-035C** (0.0% -> 14.3%)
  - ref: `tiny tim is putting a hat on`
  - E1: `tiny tim is putting a hat on`
  - E2: `a tiny tim is putting a hat on`
- **03F-Assessment-029C** (12.5% -> 25.0%)
  - ref: `naughty neil saw a robin in a nest`
  - E1: `naughty nails saw a robin in a nest`
  - E2: `a naughty nail saw a robin in a nest`
# Work with several people

Several people label one dataset, each in a browser of their own. The work is shared out, a second person labels the same files, the two answers are
compared and settled, and whoever saves over newer labels of somebody else in an editor is asked first.

## Sub-features

- `people-conflict` asks whose labels stay when somebody else saved first.
- `people-assign` shares out files and shows who has how much to do.
- `people-agree` lets a second person label the same files and measures the agreement.
- `people-settle` decides the differences one by one.
- `people-split` keeps chosen files out of every training, as the test part.
- `people-cli` does all but the first from the command line.

## How to get to it (user POV)

- GUI: a dataset (`/data/N`) → card `People` → `Your name`, `Assign…`, `Agreement…`; card `Split` → `Change…` (not for actions and
  anomalies).
- `cvlib annotate assign|second|agree|settle|split` in a terminal.

## Driving it with control.py

Preconditions: a fresh run. `--who bo` does a step in the browser of a second person.

- **A project with four pictures.**
  ```bash
  B open /data
  B click --role button --name "New project"
  B fill --css '#pj-name' --value "verify together"
  B check --role radio --name "Image classification"
  B fill --css '#pj-labels' --value "cat, dog"
  B click --role button --name Create --exact
  B click --role button --name "Add images or videos" --nth 0
  B upload --css 'input[type="file"][multiple]' --file datasets/synthetic_action/pose/images/train_000_004.png --file datasets/synthetic_action/pose/images/train_000_008.png --file datasets/synthetic_action/pose/images/train_000_012.png --file datasets/synthetic_action/pose/images/train_000_016.png
  B wait --role status --has "Added 4 files"
  ```
- **Two people on one picture.** Bo says dog; my cat then asks. `Load theirs` shows dog, and my next key is saved without a question.
  ```bash
  B open /data/1 --who bo
  B fill --label "Your name" --value Bo --who bo
  B press Enter --who bo
  B open /annotate/1
  B wait --role radio --name cat
  B open /annotate/1 --who bo
  B wait --role radio --name cat --who bo
  B press 2 --who bo
  B api /api/annotate/items/1 --get annotations.*.label_id --is '[2]'
  B press 1
  B wait --role dialog --name "Changed by somebody else" --has Bo
  B screenshot together/conflict
  B click --role button --name "Load theirs"
  B wait --role radio --name dog
  B api /api/annotate/items/1 --get annotations.*.label_id --is '[2]'
  B press 1
  B api /api/annotate/items/1 --get annotations.*.label_id --is '[1]'
  ```
- **Share out.** Ann and Bo get two files each.
  ```bash
  B open /data/1
  B click --role button --name "Assign…"
  B fill --css '#pa-names' --value "Ann, Bo"
  B click --role button --name "Share out"
  B wait --role dialog --has "Ann: 2 · Bo: 2"
  B press Escape
  B wait --testid people --has "0/2"
  ```
- **A second opinion.** Cy gets all four files in a dataset of their own. The first says cat, cat, dog; Cy says cat, dog, cat.
  ```bash
  B open /annotate/1
  B press 1 Enter
  B wait-url 'annotate/2'
  B press 1 Enter
  B wait-url 'annotate/3'
  B press 2 Enter
  B wait-url 'annotate/4'
  B open /data/1
  B click --role button --name "Agreement…"
  B fill --css '#pg-who' --value Cy
  B fill --css '#pg-share' --value 1
  B click --role button --name Create --exact
  B wait --role dialog --has "is ready, without labels"
  B click --role link --name "Open it"
  B wait-url '/data/2'
  B open /annotate/5 --who cy
  B press 1 Enter --who cy
  B wait-url 'annotate/6' --who cy
  B press 2 Enter --who cy
  B wait-url 'annotate/7' --who cy
  B press 1 Enter --who cy
  B wait-url 'annotate/8' --who cy
  B open /data/1
  B click --role button --name "Agreement…"
  B wait --testid agreement --has "2 files differ"
  B screenshot together/agreement
  ```
- **Settle.** The second answer counts for file 2, the first one for file 3.
  ```bash
  B click --role link --name "Decide whose labels count"
  B wait --testid answer-first --has cat
  B wait --testid answer-second --has dog
  B press 2
  B wait --text "1 of 2 decided"
  B wait --testid answer-first --has dog
  B press 1
  B wait --text "2 of 2 decided"
  B api /api/annotate/items/2 --get annotations.*.label_id --is '[2]'
  B api /api/annotate/items/3 --get annotations.*.label_id --is '[2]'
  ```
- **Take it back, and settle from a terminal.** A decision can be undone. `settle --take` then decides all open files; a name that cannot be used
  stops it before anything is written.
  ```bash
  B open /data/1/settle/2
  B click --role button --name "Take the decision back"
  B wait --text "1 of 2 decided"
  B api /api/annotate/items/2 --get annotations.*.label_id --is '[1]'
  CLI --has "1 files are open" -- annotate settle 1 2
  CLI --fails --has "is not a name" -- annotate settle 1 2 --take second --by -
  B api /api/annotate/items/2 --get annotations.*.label_id --is '[1]'
  CLI --has "1 files settled" -- annotate settle 1 2 --take second --by Cy
  B api /api/annotate/items/2 --get annotations.*.label_id --is '[2]'
  B api /api/annotate/items/2 --get item.reviewed_by --is '"Cy"'
  CLI --has "3 files compared" -- annotate agree 1 2
  CLI --has Ann -- annotate assign 1
  ```
- **A fixed test part.** One file goes into the test for good.
  ```bash
  B open /data/1
  B click --role button --name "Change…"
  B fill --label "Items whose name contains" --value train_000_016
  B wait --text "1 items" --exact
  B click --role button --name Apply --exact
  B wait --role dialog --has "Changed 1 item"
  B press Escape
  B wait --testid split --has Test
  B api /api/annotate/items/4 --get item.split --is '"test"'
  CLI --has "test 1" -- annotate split 1
  ```
- **Proof.** `together/conflict.png`, `together/agreement.png` and the stored classes after the decisions.

## Gotchas

- Names are kept in the browser: use `--who` and never two pages of one browser, or both people have the same name.
- The second dataset has files with numbers of its own (5 to 8 here) and no labels.
- The agreement counts only files that both sides finished.
- `settle --by` is looked at only when `--take` is given and a file is open.
- Videos of an action project and `settle` in a terminal overwrite without asking.

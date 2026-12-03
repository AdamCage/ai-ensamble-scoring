# EpistemeOS registration for the SBA replication

The native records fix the question, competing explanations and the written statistical protocol before prediction. The registration binds SHA-256 digests of the program, source training table, blind test table, design manifest and sorted test IDs. The prediction checkpoint binds the complete prediction file and freeze manifest before outcome release. The evidence checkpoint binds the released tables, paired primary ROC-AUC estimate, independent same-data point reanalysis and actual reviewer notes.

| Stage | Summary | Events | Command receipts | Native backup |
| --- | --- | --- | --- | --- |
| Preregistration | [Summary](preregistration.json) | [Events](preregistration.events.jsonl) | [Receipts](preregistration.receipts.jsonl) | [Backup](preregistration.zip) |
| Blind prediction freeze | [Summary](prediction_registration.json) | [Events](prediction_registration.events.jsonl) | [Receipts](prediction_registration.receipts.jsonl) | [Backup](prediction_registration.zip) |
| Linked evidence | [Summary](evidence.json) | [Events](evidence.events.jsonl) | [Receipts](evidence.receipts.jsonl) | [Backup](evidence.zip) |

From the repository root, with a local Git clone of EpistemeOS, verify the published backups at the pinned upstream commit.

```powershell
python -m research.episteme_credit.replication verify --episteme ../EpistemeOS --phase preregistration
python -m research.episteme_credit.replication verify --episteme ../EpistemeOS --phase prediction_registration
python -m research.episteme_credit.replication verify --episteme ../EpistemeOS --phase evidence
```

The point reanalysis uses sorted non-events and binary searches to count event–non-event score pairs with half credit for ties. It reuses the released outcomes and predictions. The mechanical gate checks that the paired point estimate agrees with the primary artifact. The independent reviewer notes and paired bootstrap interval are linked artifacts. Scientific validity remains `not_assessed` inside EpistemeOS. The program and tools share one trusted local OS account, so the event sequence documents the procedural embargo and does not establish independent timestamping or access control.

The literature catalog records the authors’ original TabICLv2 description and earlier work on cross-domain credit-risk transfer. These references do not validate the SBA estimate. [TabICLv2 preprint](https://arxiv.org/abs/2602.11139v2) · [ICML paper](https://proceedings.mlr.press/v306/qu26a.html) · [Suryanto et al.](https://doi.org/10.3389/frai.2022.868232)

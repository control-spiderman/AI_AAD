# Release validation

Validation was completed on 2026-08-10 before public deployment. The private ECG fixture used for these checks is not included in the repository.

## Compact-bundle parity

The compact bundle replaces the runtime text encoder with the fixed query's final 512-dimensional representation. The original full inference graph and compact release were compared component by component using the same trained checkpoint and the same vector-PDF waveform.

| Check | Result |
| --- | ---: |
| ECG feature-map maximum absolute difference | 0 |
| Direct ECG-logit maximum absolute difference | 0 |
| TQN-logit maximum absolute difference | 0 |
| Fixed query-vector maximum absolute difference on CPU | 8.20e-8 |
| Full versus compact score difference on CPU | 2.98e-8 |
| Full versus compact score difference on GPU | 0 |

The full and compact GPU score was `0.250283449888`. CPU execution produced `0.249354869127` for the full graph and `0.249354898930` for the compact graph. This CPU/GPU difference reflects floating-point backend behavior; it is not introduced by compacting the model.

## Parser and interface checks

- A private study-format vector PDF was parsed to model and display tensors of shape `(12, 1000)`.
- The reconstructed 4 x 3 plus rhythm-strip figure was visually checked against the source layout.
- The last-layer cross-attention overlay was rendered and visually checked.
- The complete upload-to-result callback ran with the real compact bundle.
- The callback returned no patient name, patient identifier, raw report text, or record date.
- The temporary inference PDF was deleted in both a unit test and the real callback path.

## Automated checks

- Unit and privacy tests: 12 passed.
- Private PDF integration test: passed.
- Ruff static checks: passed.
- Python bytecode compilation: passed.

## Bundle integrity

`taad_ecg_inference.pt` SHA-256:

```text
0d43f3b4815c06e353f60dd5c49bc10d225060e55bcbd830ec6cd1e460f90318
```


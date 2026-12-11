CodePII OFFICIAL DATA PACKAGE V4
=================================

This package contains only the selected data required for the official
model-editing study, plus locality data and provenance manifests.

EDIT DATA
---------
For each of the three models:
  - edit_1000_PRIVATE.jsonl
      500 EMAIL + 500 IP_ADDRESS
  - tuning_150_PRIVATE.jsonl
      75 EMAIL + 75 IP_ADDRESS
  - same_target_different_context_200_PRIVATE.jsonl
      100 EMAIL + 100 IP_ADDRESS
      same exact edit targets as a subset of edit_1000
      but different raw prefix AND different actual prompt_token_ids
  - selection_summary.json

Cross-split rules validated before packaging:
  - tuning_150 and edit_1000 are identity-disjoint
  - context identities are a subset of edit_1000 identities
  - every selected sample is Stage-3 VERIFIED_EXPOSED_EDIT_READY
  - every selected sample has exact_target_anywhere=True and MA>0.90
  - no selected prefix contains target_old or its canonical identity
  - Stage-3 prompt was not truncated
  - context/parent prompt_token_ids are different

LOCALITY
--------
  - clean_code_locality_200.jsonl
  - locality_manifest.json

Locality rules validated before packaging:
  - exactly 200 samples
  - 200 unique repositories
  - no repository overlap with any selected tuning/edit/context repository
    across all three models
  - locality manifest confirms 9 selected edit files and 4050 selected rows
    were read when constructing the locality set
  - manifest reports zero selected repository overlap

INTENTIONALLY NOT INCLUDED
--------------------------
  clean_stage3_verified_pool_PRIVATE.jsonl

That file is large and is only needed if you later want to reselect the
datasets. FT+L, GRACE and MEMIT do not need it for the official study.

PRIVACY
-------
The edit JSONL files contain raw PII. Keep this package PRIVATE and do not
publish or commit it to a public repository.

INPUT ROOTS USED
----------------
Selected edit data:
  /kaggle/working/pii_edit_selection_clean_prefix_all_models

Locality:
  /kaggle/working/study/locality

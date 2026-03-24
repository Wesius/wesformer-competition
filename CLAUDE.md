Local repo notes:

- Submission identity lives in `.env`, not `config.yaml`.
- Keep these keys in `.env`:
  - `WESFORMER_NAME`
  - `WESFORMER_API_KEY`
- When setting up this repo for a user, read `.env` and write that user's name and API key there.
- Do not put the submitter name or API key in tracked repo files.
- If you make architectural changes, always double- and triple-check that `bytes_per_token_infer` stays accurate.
- Any architecture change that affects what weights, cache, or projections are touched during decode should be reflected in the inference-memory accounting.

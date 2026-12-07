# Clef source attribution

`scripts/clef_schema.py` is an unmodified copy (filename changed) of
Cloudflare/Clef `joint_schema_model.py`, released under Apache-2.0.
The original license is preserved in `LICENSE-APACHE-2.0`.

- Source: https://huggingface.co/Cloudflare/clef/blob/1292a46133f65be78d4951dd4b99e1cd333c83d4/joint_schema_model.py
- Revision: `1292a46133f65be78d4951dd4b99e1cd333c83d4`
- Original and local source SHA256: `2e6032fb021613363d19ce51e561f313b93a465f0f7fd0b95b5b13c8cf8e9ac9`
- Original license SHA256: `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a`

The surrounding `mind_decision.py` adapter is owned MIT source. It calls the
original Clef implementation directly and uses Transformers/PEFT for loading,
LoRA, training and saving. No Clef weights or upstream AGPL wrapper are bundled.

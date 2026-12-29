# The further score tables of the replication

One of the five further tables comes from our own snapshot (the 409 configurations with nine benchmarks). The other four are public. We redistribute the two whose source states a licence that allows it. For the other two this file gives the address and the hash of the copy that we analysed. All were downloaded on 28 December 2026.

| Table | Address | Licence stated by the source | File expected here | SHA-256 of our copy |
|---|---|---|---|---|
| Epoch AI, benchmark table behind the capabilities index | https://epoch.ai/data/eci_benchmarks.csv | CC BY 4.0 | `epoch_eci.csv` (included) | `d70f644043647d96ff276aa06e7279b11c9a56ef419ea8c4e65c73776b947501` |
| Desai et al. (2026), model scores | https://huggingface.co/datasets/madesai/what-ai-benchmarks-actually-measure | CC BY 4.0 | `desai_model_scores.csv` (included, converted from the parquet file) | `bd1a38c51187973f09f6375d69b4f10dfe96539258074fa39c6c7d41f10aec9b` |
| Open LLM Leaderboard v2, results table | https://huggingface.co/datasets/open-llm-leaderboard/contents | none stated on the page | `oll2.parquet` as downloaded, `oll2.csv` converted from it with pandas | `f13a7061e63133bc8745d89f8c7a56148584940ede22d3b27e21cad1e078dca5` (parquet), `3e87d160eb9b4205f8d00992547e37528725d6f3a5b5c8f6b74e71d3296584dd` (CSV) |
| HELM scores analysed by Burnell et al. (2023) | https://github.com/RyanBurnell/revealing-LLM-capabilities, file `helm_data.csv` | none found in the repository | `helm/repo/helm_data.csv` | `957acbe6119795d435d0b35de76492b114338b9f0bf48870093e1388e6971acb` |

The scripts `u8`, `u9_bent_replication`, `u11`, `u14`, `u18`, `u24`, `u25`, `u26`, `u29`, `u30`, `u31` and `u37` need all four files, and `u33` needs both files of the Open LLM Leaderboard v2. The numbers and the tables of the paper can be rebuilt without them. To run them, download the two that are not included and put them where the table says. `sha256sum` shows whether a copy is the one that we analysed. A later download of a live table may differ.

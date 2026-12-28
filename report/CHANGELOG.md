# GPT v1 Historical Results Update

- Added 54 records from GPT v1 runs A and B and the cosine-decay continuation. The records include 22 entries from the experiment notes and 32 from console logs. The original notebook contains another 50 continuation records.
- Kept the original step labels for each run. One cosine observation carries both console step 2,000 and reported global step 27,000. The CSV retains both entries with their sources. The other global labels lack matching console records, and links between the runs' checkpoints and optimizer states remain unverified.
- Updated the CSV and figures to show training loss and validation loss separately. Each run has its own panel, and the figures show only recorded points.
- Run B reached a validation loss of 4.9738 and perplexity of 144.58 at step 9,300. The archived checkpoint used for test evaluation had a validation loss of 4.9692 and perplexity of 143.91 at notebook step 7,300. The full historical validation minimum is unknown.
- The archived test evaluation recorded a loss of 5.0320 and perplexity of 153.24 over 284,613 targets. GPT v1 has 11,195,776 trainable parameters. The README and technical report document the expanded record and its limits.

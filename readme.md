# Embeddings demo

A quick demo on how embeddings can help in returning search results that are closely/semantically related.

This demo uses an old copy of the Europeana Fashion Thesaurus and only embedded the english preflabels.

The scripts are written with A LOT OF help from Claude Sonnet 4.5.
But The models run locally.

This one uses **all-MiniLM-L6-v2**, available under this license "Apache License 2.0".

Use at your own risk.

## example output

Searching for: 'raingear'

Top 10 matches:
------------------------------------------------------------
 1. raincoat                                 (0.5696)
 2. headgear                                 (0.5688)
 3. rain boots                               (0.5429)
 4. pareo                                    (0.4782)
 5. umbrella                                 (0.4744)
 6. stomacher                                (0.4454)
 7. barracoat                                (0.4390)
 8. tripe                                    (0.4359)
 9. camiknickers                             (0.4273)
10. boutonniere                              (0.4226)

# Quick setup

Run the setup script

```./setup_env.sh```

Then, run the search script

```python search_thesaurus.py```


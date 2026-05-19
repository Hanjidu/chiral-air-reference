# Data Schema

The reference scripts expect JSONL records. Each line is one relational example.

Required fields:

- `subject`: canonical subject string.
- `relation`: relation label or relation identifier.
- `object`: canonical object string.
- `forward_query`: query in the subject-to-object direction.
- `inverse_query`: query in the object-to-subject direction.
- `answer_id`: expected answer identifier for inverse retrieval.

Optional fields:

- `answer_label`
- `domain`
- `source_id`
- `metadata`

Example:

```json
{"subject":"Ada Lovelace","relation":"born_in","object":"London","forward_query":"Where was Ada Lovelace born?","inverse_query":"Who was born in London?","answer_id":"Ada Lovelace"}
```


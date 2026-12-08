-- Settled, labelled issues with a frozen, time-based split.
select
    repo,
    issue_number,
    created_at,
    title,
    body,
    target_labels,
    case
        when created_at < '{{ var("val_start") }}'::timestamptz then 'train'
        when created_at < '{{ var("test_start") }}'::timestamptz then 'val'
        when created_at < '{{ var("test_end") }}'::timestamptz then 'test'
        else 'future'
    end as split
from {{ ref('int_issue_targets') }}
where labels_settled
  and cardinality(target_labels) > 0

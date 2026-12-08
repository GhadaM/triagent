-- Fails if the splits overlap in time: train must be older than val, and val older than test.
with bounds as (
    select
        max(created_at) filter (where split = 'train') as last_train,
        min(created_at) filter (where split = 'val') as first_val,
        max(created_at) filter (where split = 'val') as last_val,
        min(created_at) filter (where split = 'test') as first_test
    from {{ ref('fct_training_issues') }}
)

select *
from bounds
where last_train >= first_val
   or last_val >= first_test

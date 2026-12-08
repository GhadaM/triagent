-- One row per issue and label.
select
    i.repo,
    i.issue_number,
    label.value as label
from {{ ref('stg_issues') }} as i
cross join lateral jsonb_array_elements_text(i.labels) as label(value)
